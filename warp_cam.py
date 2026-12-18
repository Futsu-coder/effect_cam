"""Warp Cam — แตะหน้าผากด้วยสองนิ้วเพื่อวาร์ปหายออกจากกล้อง

ปุ่มลัด (ในหน้าต่างพรีวิว):
    B / คลิกปุ่ม "New BG"   ถ่ายพื้นหลังใหม่ (นับถอยหลัง 3 วิ)
    W / คลิกปุ่ม "Warp"     วาร์ปออก/กลับ ด้วยคีย์บอร์ด (สำรอง)
    D                       เปิด/ปิด debug overlay
    Q / Esc                 ออก

รัน:
    .venv/bin/python warp_cam.py                 # พรีวิวอย่างเดียว
    .venv/bin/python warp_cam.py --vcam          # ส่งออกเป็นกล้องเสมือนด้วย

โครงสร้างเธรด (เพื่อให้ได้ 30 fpsb):
    CameraThread   อ่านกล้องตลอดเวลา เก็บเฟรมล่าสุด
    SegmentThread  แยกคนออกจากฉาก (mask) ทุกเฟรมใหม่
    GestureThread  ตรวจมือ+หน้า หาท่าวาร์ป (~15-20 ครั้ง/วิ พอสำหรับท่าทาง)
    main           ประกอบภาพ + เอฟเฟกต์ + แสดงผล ตามจังหวะกล้อง
"""

from __future__ import annotations

import argparse
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODELS = {
    "selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "blaze_face_short_range.tflite": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
}

WINDOW = "Warp Cam"
GESTURE_HOLD_SEC = 0.5      # ต้องค้างท่านานเท่านี้ถึงจะวาร์ป
GESTURE_COOLDOWN_SEC = 1.5  # กันวาร์ปซ้ำติดกัน
WARP_DURATION_SEC = 0.75
BG_COUNTDOWN_SEC = 3.0
BG_CAPTURE_FRAMES = 20
BG_ADAPT_RATE = 0.03        # ความเร็วที่พื้นหลังตามแสงที่เปลี่ยน
BG_ADAPT_MAX_DIFF = 18      # ปรับเฉพาะพิกเซลที่ต่างจากพื้นหลังน้อยกว่านี้ (0-255)
PERSON_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))  # รัศมี ~25px ที่ภาพเล็ก (~50px ภาพเต็ม)
WORK_WIDTH = 640            # ความกว้างภาพสำหรับตรวจจับและคำนวณเอฟเฟกต์ (เล็กลง = เร็วขึ้น)
GLOW_COLOR = np.array([255, 230, 200], np.float32)  # BGR ฟ้าเงินแบบ Ultra Instinct
DATA_DIR = Path.home() / ".local/share/warp_cam"
BG_FILE = DATA_DIR / "background.png"   # พื้นหลังที่ถ่ายล่าสุด (ใช้ร่วมกันทุกโหมด)


def ensure_models() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        path = MODEL_DIR / name
        if not path.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(url, path)


def to_mp_image(small_bgr: np.ndarray) -> mp.Image:
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB))


class Timestamps:
    """MediaPipe VIDEO mode ต้องการ timestamp เพิ่มขึ้นเสมอ (แยกต่อโมเดล)"""

    def __init__(self) -> None:
        self.last = 0

    def next(self) -> int:
        self.last = max(int(time.monotonic() * 1000), self.last + 1)
        return self.last


# ---------------------------------------------------------------- threads
class CameraThread(threading.Thread):
    def __init__(self, cap: cv2.VideoCapture, work_size: tuple[int, int],
                 out_size: tuple[int, int] | None = None) -> None:
        super().__init__(daemon=True)
        self.cap = cap
        self.work_size = work_size
        self.out_size = out_size   # (W, H) ถ้ากล้องให้ขนาดอื่น ให้ย่อ/ขยายเป็นขนาดนี้
        self.cond = threading.Condition()
        self.seq = 0
        self.frame: np.ndarray | None = None
        self.small: np.ndarray | None = None
        self.running = True

    def run(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if self.out_size and (frame.shape[1], frame.shape[0]) != self.out_size:
                frame = cv2.resize(frame, self.out_size, interpolation=cv2.INTER_AREA)
            small = cv2.resize(frame, self.work_size, interpolation=cv2.INTER_AREA)
            with self.cond:
                self.frame, self.small = frame, small
                self.seq += 1
                self.cond.notify_all()

    def wait_new(self, last_seq: int, timeout: float = 1.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or not self.running, timeout)
            return self.seq, self.frame, self.small


class Models:
    """โหลดโมเดลครั้งเดียว ใช้ซ้ำได้ทุกครั้งที่เปิด/ปิดกล้อง (โหมด service)"""

    def __init__(self) -> None:
        ensure_models()
        base = mp_python.BaseOptions
        video = vision.RunningMode.VIDEO
        self.segmenter = vision.ImageSegmenter.create_from_options(
            vision.ImageSegmenterOptions(
                base_options=base(model_asset_path=str(MODEL_DIR / "selfie_segmenter.tflite")),
                running_mode=video, output_confidence_masks=True, output_category_mask=False,
            )
        )
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=base(model_asset_path=str(MODEL_DIR / "hand_landmarker.task")),
                running_mode=video, num_hands=2,
            )
        )
        self.face = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(
                base_options=base(model_asset_path=str(MODEL_DIR / "blaze_face_short_range.tflite")),
                running_mode=video,
            )
        )
        self.ts_seg, self.ts_hand, self.ts_face = Timestamps(), Timestamps(), Timestamps()


class SegmentThread(threading.Thread):
    """ให้ mask (0..1, ขนาด WORK) ของเฟรมล่าสุด"""

    def __init__(self, cam: CameraThread, models: Models) -> None:
        super().__init__(daemon=True)
        self.cam = cam
        self.models = models
        self.mask: np.ndarray | None = None
        self.ms = 0.0

    def run(self) -> None:
        seq = 0
        m_ = self.models
        while self.cam.running:
            seq, _, small = self.cam.wait_new(seq)
            if small is None or not self.cam.running:
                continue
            t = time.monotonic()
            res = m_.segmenter.segment_for_video(to_mp_image(small), m_.ts_seg.next())
            m = res.confidence_masks[0].numpy_view()
            m = (m[..., 0] if m.ndim == 3 else m).astype(np.float32)
            if m.shape[:2] != small.shape[:2]:
                m = cv2.resize(m, (small.shape[1], small.shape[0]))
            self.mask = m
            self.ms = (time.monotonic() - t) * 1000


@dataclass
class GestureState:
    active: bool = False
    box: tuple[int, int, int, int] | None = None     # กรอบหน้าผาก (พิกัด WORK)
    tips: list[tuple[float, float]] = field(default_factory=list)  # ปลายนิ้วชี้/กลาง (0..1)


class GestureThread(threading.Thread):
    def __init__(self, cam: CameraThread, models: Models) -> None:
        super().__init__(daemon=True)
        self.cam = cam
        self.models = models
        self.state = GestureState()
        self.ms = 0.0

    def run(self) -> None:
        seq = 0
        m_ = self.models
        while self.cam.running:
            seq, _, small = self.cam.wait_new(seq)
            if small is None or not self.cam.running:
                continue
            t = time.monotonic()
            img = to_mp_image(small)
            faces = m_.face.detect_for_video(img, m_.ts_face.next())
            hands = m_.hands.detect_for_video(img, m_.ts_hand.next())
            h, w = small.shape[:2]
            box = forehead_box(faces, w, h)
            tips = [(lm[i].x, lm[i].y) for lm in hands.hand_landmarks for i in (8, 12)]
            self.state = GestureState(is_warp_gesture(hands, box, w, h), box, tips)
            self.ms = (time.monotonic() - t) * 1000


# ---------------------------------------------------------------- gesture
def _extended(lm, tip: int, pip: int) -> bool:
    wrist = lm[0]
    d_tip = (lm[tip].x - wrist.x) ** 2 + (lm[tip].y - wrist.y) ** 2
    d_pip = (lm[pip].x - wrist.x) ** 2 + (lm[pip].y - wrist.y) ** 2
    return d_tip > d_pip * 1.15


def forehead_box(faces, w: int, h: int):
    """กรอบหน้าผาก (x0, y0, x1, y1) เป็นพิกเซลของภาพที่ตรวจจับ หรือ None"""
    if not faces.detections:
        return None
    det = max(faces.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height)
    bb = det.bounding_box
    kps = det.keypoints  # 0 = ตาขวา, 1 = ตาซ้าย
    eye_y = (kps[0].y + kps[1].y) / 2 * h if len(kps) >= 2 else bb.origin_y + bb.height * 0.4
    x0 = bb.origin_x - bb.width * 0.15
    x1 = bb.origin_x + bb.width * 1.15
    y0 = bb.origin_y - bb.height * 0.45
    y1 = eye_y + bb.height * 0.05
    return int(x0), int(y0), int(x1), int(y1)


def is_warp_gesture(hands, box, w: int, h: int) -> bool:
    """ท่า Instant Transmission: นิ้วชี้+นิ้วกลางเหยียด นิ้วนาง+ก้อยงอ ปลายนิ้วแตะหน้าผาก"""
    if box is None or not hands.hand_landmarks:
        return False
    x0, y0, x1, y1 = box
    for lm in hands.hand_landmarks:
        two_fingers = (
            _extended(lm, 8, 6) and _extended(lm, 12, 10)
            and not _extended(lm, 16, 14) and not _extended(lm, 20, 18)
        )
        if not two_fingers:
            continue
        tips = [(lm[i].x * w, lm[i].y * h) for i in (8, 12)]
        if all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in tips):
            return True
    return False


# ---------------------------------------------------------------- background
def inpaint(img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """เติมส่วนที่ไม่เคยเห็นพื้นหลังจริง (ทำบนภาพย่อเพื่อความเร็ว)"""
    if not hole.any():
        return img
    h, w = img.shape[:2]
    s = 4
    small = cv2.resize(img, (w // s, h // s), interpolation=cv2.INTER_AREA)
    hs = cv2.resize(hole.astype(np.uint8) * 255, (w // s, h // s), interpolation=cv2.INTER_NEAREST)
    hs = cv2.dilate(hs, np.ones((5, 5), np.uint8))
    filled = cv2.inpaint(small, hs, 7, cv2.INPAINT_TELEA)
    filled = cv2.GaussianBlur(cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 3)
    return np.where(hole[..., None], filled, img)


class Background:
    def __init__(self) -> None:
        self.image: np.ndarray | None = None   # uint8 ที่ใช้แสดง
        self._acc: np.ndarray | None = None    # float32 สำหรับค่อย ๆ ปรับตามแสง
        self._seen: np.ndarray | None = None
        self.countdown_until: float | None = None
        self._sum: np.ndarray | None = None
        self._count: np.ndarray | None = None
        self._frames_left = 0
        self._finishing = False
        self._tick = 0
        self.message = ""
        self.message_until = 0.0
        self.on_message = None   # callback(str) เมื่อถ่ายพื้นหลังเสร็จ (โหมด service ใช้แจ้งเตือน)

    def request_capture(self) -> None:
        if self._finishing:
            return
        self.countdown_until = time.monotonic() + BG_COUNTDOWN_SEC
        self._frames_left = 0

    @property
    def capturing(self) -> bool:
        return self.countdown_until is not None or self._frames_left > 0 or self._finishing

    def _set(self, img: np.ndarray, seen: np.ndarray | None = None) -> None:
        self.image = img
        self._acc = img.astype(np.float32)
        # 1 = พิกเซลนี้เคยเห็นพื้นหลังจริง, 0 = ยังเป็นส่วนที่เดา (inpaint) — จะถูกเติมเมื่อเห็นจริง
        self._seen = np.ones(img.shape[:2], np.uint8) if seen is None else seen.astype(np.uint8)

    def load(self, size: tuple[int, int]) -> bool:
        """โหลดพื้นหลังที่บันทึกไว้ (ถ้าขนาดตรงกัน)"""
        img = cv2.imread(str(BG_FILE)) if BG_FILE.exists() else None
        if img is None or (img.shape[1], img.shape[0]) != size:
            return False
        self._set(img)
        return True

    def _save(self, img: np.ndarray) -> None:
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            tmp = BG_FILE.with_suffix(".tmp.png")
            cv2.imwrite(str(tmp), img)
            tmp.replace(BG_FILE)
        except OSError as e:
            print(f"save background failed: {e}")

    @staticmethod
    def empty_zone(mask_small: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """พิกเซลที่ "แน่ใจว่าไม่มีคน" (uint8 0/1 ขนาดเต็ม)

        ขยายเขตคนออกไปเผื่อ ~50px เพราะ mask ขอบนุ่ม/ช้ากว่าภาพ 1 เฟรม และมีเงา/ผมฟู
        ถ้าไม่เผื่อ ขอบตัวจะค่อย ๆ ซึมเข้าไปในพื้นหลังจนเห็นเป็นเงาคนจาง ๆ
        """
        person = (mask_small > 0.15).astype(np.uint8)
        person = cv2.dilate(person, PERSON_DILATE_KERNEL)
        return cv2.resize(1 - person, size, interpolation=cv2.INTER_NEAREST)

    def update(self, frame: np.ndarray, mask_small: np.ndarray, warped: bool) -> None:
        now = time.monotonic()
        H, W = frame.shape[:2]
        if self.countdown_until is not None and now >= self.countdown_until:
            self.countdown_until = None
            self._frames_left = BG_CAPTURE_FRAMES
            self._sum = np.zeros(frame.shape, np.float32)
            self._count = np.zeros(frame.shape[:2], np.float32)

        if self._frames_left > 0:
            # เก็บเฉพาะพิกเซลที่ไม่มีคน — ยืนอยู่ในเฟรมก็ยังถ่ายได้บางส่วน
            empty = self.empty_zone(mask_small, (W, H))
            cv2.accumulate(frame, self._sum, mask=empty)
            cv2.accumulate(empty.astype(np.float32), self._count)
            self._frames_left -= 1
            if self._frames_left == 0:
                # รวมภาพ/inpaint ใช้เวลา 30-170ms — ทำในเธรดแยกเพื่อไม่ให้ภาพสะดุด
                self._finishing = True
                threading.Thread(target=self._finish_capture,
                                 args=(self._sum, self._count, self.image, frame.shape), daemon=True).start()
            return
        if self._finishing:
            return

        # ค่อย ๆ ปรับพื้นหลังตามแสงที่เปลี่ยน (ทุก 3 เฟรม) เฉพาะจุดที่
        #   1) อยู่นอกเขตคน (เผื่อขอบแล้ว) และ
        #   2) ต่างจากพื้นหลังเดิมไม่มาก — แสงเปลี่ยนค่อย ๆ แต่คน/เงา/ของที่ขยับต่างมาก
        self._tick += 1
        if self._acc is not None and not warped and self._tick % 3 == 0:
            empty = self.empty_zone(mask_small, (W, H))
            diff = cv2.cvtColor(cv2.absdiff(frame, self.image), cv2.COLOR_BGR2GRAY)
            unseen_now = empty & (1 - self._seen)   # ส่วนที่เคยเดาไว้ แต่ตอนนี้เห็นจริงแล้ว -> แทนที่ทันที
            empty &= (diff < BG_ADAPT_MAX_DIFF).view(np.uint8)
            cv2.accumulateWeighted(frame, self._acc, BG_ADAPT_RATE * 3, mask=empty)
            if unseen_now.any():
                cv2.copyTo(frame.astype(np.float32), unseen_now, self._acc)
                self._seen |= unseen_now
            self.image = cv2.convertScaleAbs(self._acc)

    def _finish_capture(self, acc_sum, count, prev, shape) -> None:
        seen = count > 0
        new = (acc_sum / np.maximum(count, 1)[..., None]).astype(np.uint8)
        if prev is not None and prev.shape == shape:
            new = np.where(seen[..., None], new, prev)
        else:
            new = inpaint(new, ~seen)
        self._set(new, seen if prev is None else None)
        self._save(new)
        self._finishing = False
        coverage = float(seen.mean())
        self.message = ("Background saved" if coverage >= 0.97
                        else f"BG saved ({coverage:.0%} clear) - step out & press B for full")
        self.message_until = time.monotonic() + 3
        if self.on_message:
            self.on_message(self.message)


# ---------------------------------------------------------------- warp effect
def smoothstep(e0: float, e1: float, x: float) -> float:
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def bump(x: float, a: float, b: float) -> float:
    """0 นอกช่วง [a, b] ขึ้นเป็น 1 ตรงกลางช่วง"""
    if x <= a or x >= b:
        return 0.0
    return float(np.sin((x - a) / (b - a) * np.pi))


class Warp:
    """วาร์ปแบบเส้นการ์ตูน: ตัวกะพริบ -> แตกเป็นแถบสั่น -> ถูกบีบเป็นเส้นแสงแนวตั้ง -> เส้นยืดแล้วหายไป

    ใช้ p = สัดส่วนที่หายไปแล้ว (0 = อยู่ครบ, 1 = หายหมด)
    วาร์ปออกเล่น p จาก 0->1, วาร์ปกลับเล่นย้อน 1->0 (เส้นแสงรวมตัวกลับเป็นคน)
    """

    STRIPE_PX = 6        # ความสูงของแถบที่สั่นซ้าย-ขวา
    STRIPE_SHIFT = 28    # ระยะสั่นสูงสุด (px)
    N_LINES = 16

    def __init__(self) -> None:
        self.warped = False           # สถานะปลายทาง (หายอยู่หรือไม่)
        self.start: float | None = None
        self._frame_i = 0

    def trigger(self, mask_small: np.ndarray, full_shape) -> None:
        if self.start is not None:
            return
        H, W = full_shape[:2]
        h, w = mask_small.shape
        sx, sy = W / w, H / h
        ys, xs = np.nonzero(mask_small > 0.5)
        if len(xs) < 50:  # ไม่เจอคน — ใช้กลางจอ
            self.cx, self.top, self.bottom, self.pw = W / 2, H * 0.15, H * 1.0, W * 0.3
        else:
            self.cx = float(np.median(xs)) * sx
            self.top = float(np.percentile(ys, 1)) * sy
            self.bottom = float(ys.max()) * sy
            self.pw = float(np.percentile(xs, 98) - np.percentile(xs, 2)) * sx
        self.cy = (self.top + self.bottom) / 2
        # ประมวลผลเฉพาะแถบแนวตั้งรอบตัว (ตัวถูกบีบเข้ากลาง ไม่มีทางออกนอกกรอบเดิม)
        margin = 70 + self.STRIPE_SHIFT
        if len(xs) < 50:
            x0, x1 = self.cx - self.pw, self.cx + self.pw
        else:
            x0, x1 = float(xs.min()) * sx, float(xs.max() + 1) * sx
        self.roi = (max(0, int(x0 - margin)), min(W, int(x1 + margin)))
        rng = np.random.default_rng()
        self.band_shift = rng.uniform(-1, 1, H // self.STRIPE_PX + 1).astype(np.float32)
        # เส้นแสง: ตำแหน่งแนวนอน (สัดส่วนของความกว้าง), ช่วงแนวตั้ง, ความหนา
        u = np.sort(rng.uniform(-0.5, 0.5, self.N_LINES))
        y0 = rng.uniform(-0.05, 0.35, self.N_LINES)
        y1 = rng.uniform(0.6, 1.05, self.N_LINES)
        th = rng.integers(1, 4, self.N_LINES)
        self.lines = list(zip(u, y0, y1, th))
        # snapshot ค่าคงที่ของวาร์ปครั้งนี้ — render ทำงานในเธรดอื่น จึงไม่อ่าน self ที่อาจถูกเปลี่ยน
        self.shape = SimpleNamespace(**{k: getattr(self, k) for k in ('cx', 'cy', 'top', 'bottom', 'pw', 'roi', 'band_shift', 'lines')})
        self.warped = not self.warped
        self.start = time.monotonic()

    def phase(self):
        """(เรียกจาก main thread) คืน (p, frame_i, shape) ของเฟรมนี้ หรือ None ถ้าไม่ได้กำลังวาร์ป"""
        if self.start is None:
            return None
        t = (time.monotonic() - self.start) / WARP_DURATION_SEC
        if t >= 1.0:
            self.start = None
            return None
        self._frame_i += 1
        return (t if self.warped else 1.0 - t), self._frame_i, self.shape

    @property
    def animating(self) -> bool:
        return self.start is not None

    @staticmethod
    def _shift_bands(img: np.ndarray, amount: float, bp: int, band_shift: np.ndarray) -> np.ndarray:
        """เลื่อนแต่ละแถบแนวนอนซ้าย/ขวาไม่เท่ากัน (ลุคภาพสั่นแบบการ์ตูน)"""
        out = np.zeros_like(img)
        H, Wr = img.shape[:2]
        for i, y in enumerate(range(0, H, bp)):
            d = int(band_shift[i] * amount)
            if d >= 0:
                out[y:y + bp, d:] = img[y:y + bp, :Wr - d]
            else:
                out[y:y + bp, :d] = img[y:y + bp, -d:]
        return out

    def render(self, frame: np.ndarray, small: np.ndarray, bg: np.ndarray, mask_small: np.ndarray,
               p: float, frame_i: int, sh: SimpleNamespace) -> np.ndarray:
        """วาดเฟรมของเอฟเฟกต์ (thread-safe: อ่านแค่อาร์กิวเมนต์)

        frame = ภาพเต็ม, small = ภาพย่อขนาดเดียวกับ mask_small, p = สัดส่วนที่หายไปแล้ว
        """

        H, W = frame.shape[:2]
        h, w = mask_small.shape
        sx, sy = W / w, H / h

        # ROI บนภาพเล็ก และตำแหน่งตรงกันบนภาพเต็ม
        xs0, xs1 = int(sh.roi[0] / sx), min(w, int(np.ceil(sh.roi[1] / sx)))
        rws = xs1 - xs0
        gx0, gx1 = int(round(xs0 * sx)), min(W, int(round(xs1 * sx)))
        cxs, cys = sh.cx / sx, sh.cy / sy

        squash = 1.0 - 0.985 * smoothstep(0.25, 0.72, p)      # ความกว้างตัวที่เหลือ
        vstretch = 1.0 + 0.10 * smoothstep(0.25, 0.72, p)     # ยืดสูงขึ้นเล็กน้อยตอนถูกบีบ
        shake = self.STRIPE_SHIFT * bump(p, 0.0, 0.62) / sx    # แถบสั่น (px ภาพเล็ก)
        whiten = 0.9 * smoothstep(0.12, 0.55, p)               # ตัวกลายเป็นแสง
        if 0.04 < p < 0.24 and frame_i % 2:              # กะพริบแบบการ์ตูน
            whiten = max(whiten, 0.75)

        roi = np.ascontiguousarray(bg[:, gx0:gx1])
        glow = np.zeros((h, rws), np.float32)

        if squash > 0.025:
            # ---- ตัวคน (ทำที่ภาพเล็ก): บีบเข้าแกนกลาง + แถบสั่น แล้วขยายขึ้น
            inv_s, inv_v = 1.0 / squash, 1.0 / vstretch
            M = np.float32([[inv_s, 0, (xs0 - cxs) * inv_s + cxs],
                            [0, inv_v, cys - cys * inv_v]])
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            person = cv2.warpAffine(small, M, (rws, h), flags=flags, borderMode=cv2.BORDER_CONSTANT)
            alpha = cv2.warpAffine(cv2.compare(mask_small, 0.5, cv2.CMP_GT), M, (rws, h),
                                   flags=flags, borderMode=cv2.BORDER_CONSTANT)
            bp = max(1, round(self.STRIPE_PX / sy))
            if shake >= 1:
                person, alpha = self._shift_bands(person, shake, bp, sh.band_shift), self._shift_bands(alpha, shake, bp, sh.band_shift)
            if whiten > 0:
                person = cv2.convertScaleAbs(person, alpha=1.0 - whiten, beta=240.0 * whiten)
            size = (gx1 - gx0, H)
            person_full = cv2.resize(person, size, interpolation=cv2.INTER_LINEAR)
            alpha_full = cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR)
            cv2.copyTo(person_full, cv2.compare(alpha_full, 127, cv2.CMP_GT), roi)

            # ---- ขอบตัวเรือง + ออร่า
            k_outline = 1.4 * bump(p, 0.0, 0.5)
            if k_outline > 0:
                edge = cv2.morphologyEx(alpha, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
                glow += cv2.GaussianBlur(edge, (0, 0), 1.2).astype(np.float32) * (k_outline / 255)
            k_aura = 0.55 * bump(p, 0.05, 0.75)
            if k_aura > 0:
                qw, qh = max(1, rws // 4), max(1, h // 4)
                q = cv2.resize(alpha, (qw, qh), interpolation=cv2.INTER_AREA).astype(np.float32) * (1 / 255)
                aura = cv2.resize(cv2.GaussianBlur(q, (0, 0), 2.0), (rws, h))
                aura -= alpha.astype(np.float32) * (0.6 / 255)
                np.clip(aura, 0, 1, out=aura)
                glow += aura * k_aura

        # ---- เส้นแสงแนวตั้ง
        lines_vis = smoothstep(0.18, 0.34, p) * (1.0 - smoothstep(0.84, 1.0, p))
        core = []
        if lines_vis > 0:
            width_now = max(sh.pw * squash, 4.0) * 0.95
            stretch = 1.0 + 0.7 * smoothstep(0.7, 1.0, p)     # เส้นยืดยาวตอนกำลังหาย
            half = (sh.bottom - sh.top) / 2 * stretch
            thin = 1.0 - smoothstep(0.72, 1.0, p)
            for u, y0, y1, th in sh.lines:
                x = sh.cx + u * width_now
                ya = sh.cy + (y0 - 0.5) * 2 * half
                yb = sh.cy + (y1 - 0.5) * 2 * half
                tk = max(1, int(round(th * thin)))
                core.append((int(x) - gx0, int(ya), int(yb), tk))
                gx = int(x / sx) - xs0
                cv2.line(glow, (gx, int(ya / sy)), (gx, int(yb / sy)), float(lines_vis), tk + 1)
            if squash <= 0.025:
                glow = cv2.GaussianBlur(glow, (0, 0), 1.0)

        glow_bgr = cv2.merge([cv2.convertScaleAbs(glow, alpha=float(c)) for c in GLOW_COLOR])
        roi = cv2.add(roi, cv2.resize(glow_bgr, (gx1 - gx0, H), interpolation=cv2.INTER_LINEAR))

        # ---- แกนเส้นแสงคม ๆ ความละเอียดเต็ม (ลุคการ์ตูน)
        if core:
            c = int(255 * lines_vis)
            for x, ya, yb, th in core:
                cv2.line(roi, (x, ya), (x, yb), (c, c, c), th, cv2.LINE_AA)

        out = bg.copy()
        out[:, gx0:gx1] = roi
        return out


# ---------------------------------------------------------------- UI
@dataclass
class Button:
    label: str
    rect: tuple[int, int, int, int]  # x0, y0, x1, y1

    def hit(self, x: int, y: int) -> bool:
        x0, y0, x1, y1 = self.rect
        return x0 <= x <= x1 and y0 <= y <= y1

    def draw(self, img: np.ndarray) -> None:
        x0, y0, x1, y1 = self.rect
        cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 40), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (230, 230, 230), 1)
        cv2.putText(img, self.label, (x0 + 10, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)


def draw_center_text(img, text, scale=3.0, color=(255, 255, 255)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 4)
    h, w = img.shape[:2]
    org = ((w - tw) // 2, (h + th) // 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), 8, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, color, 4, cv2.LINE_AA)


def draw_status(img, text, y=None, color=(255, 255, 255)):
    h = img.shape[0]
    y = y if y is not None else h - 15
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


class FpsMeter:
    def __init__(self) -> None:
        self.t, self.n, self.fps = time.monotonic(), 0, 0.0

    def tick(self) -> float:
        self.n += 1
        now = time.monotonic()
        if now - self.t >= 1:
            self.fps, self.t, self.n = self.n / (now - self.t), now, 0
        return self.fps


# ---------------------------------------------------------------- main
def camera_users(dev: str) -> list[str]:
    """ชื่อโปรแกรมอื่นที่เปิดอุปกรณ์กล้องนี้ค้างอยู่ (อ่านจาก /proc)"""
    import os
    try:
        target = os.path.realpath(dev)
    except OSError:
        return []
    users = set()
    for pid in filter(str.isdigit, os.listdir("/proc")):
        if int(pid) == os.getpid():
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                if os.readlink(f"/proc/{pid}/fd/{fd}") == target:
                    with open(f"/proc/{pid}/comm") as f:
                        users.add(f"{f.read().strip()} (pid {pid})")
                    break
        except OSError:
            continue
    return sorted(users)


def open_camera(src, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    # อย่าตั้ง CAP_PROP_BUFFERSIZE=1 — กล้องนี้จะตกเหลือ 15 fps (CameraThread อ่านเฟรมล่าสุดให้อยู่แล้ว)
    return cap


class Pipeline:
    """กล้องจริง -> ตรวจจับ -> พื้นหลัง/ท่าทาง -> เอฟเฟกต์ ใช้ร่วมกันทั้งโหมดหน้าต่างและโหมด service

    start()/stop() เปิด-ปิดกล้องจริงได้หลายครั้ง (โมเดลโหลดไว้ครั้งเดียว)
    """

    def __init__(self, models: Models, bg: Background, warp: Warp, size: tuple[int, int]) -> None:
        self.models, self.bg, self.warp = models, bg, warp
        self.W, self.H = size
        self.work = (WORK_WIDTH, round(self.H * WORK_WIDTH / self.W))
        self.cap: cv2.VideoCapture | None = None
        self.cam: CameraThread | None = None
        self.seg: SegmentThread | None = None
        self.gest: GestureThread | None = None
        # เอฟเฟกต์ใช้ ~15-20ms/เฟรม — ให้ 2 เธรดวาดเฟรมสลับกันแบบ pipeline
        # แลกกับดีเลย์คงที่ 1 เฟรม (~33ms) แต่ไม่มีเฟรมตกตอนวาร์ป
        self.render_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="render")
        self.pending: deque = deque()   # ผลลัพธ์ที่รอส่งออก (ndarray หรือ Future) เรียงตามลำดับเฟรม
        self.seq = 0
        self.t0 = 0.0
        self.gesture_since: float | None = None
        self.last_warp = 0.0
        self.gestures_enabled = True   # ปิดได้จาก UI ถ้าไม่อยากให้ท่าทางสั่งวาร์ป

    @property
    def running(self) -> bool:
        return self.cam is not None

    def start(self, src) -> str | None:
        """เปิดกล้องจริง คืนข้อความ error หรือ None ถ้าสำเร็จ"""
        cap = open_camera(src, self.W, self.H)
        ok, _ = cap.read()
        if not ok:
            cap.release()
            dev = f"/dev/video{src}" if isinstance(src, int) else str(src)
            users = camera_users(dev)
            return f"เปิดกล้อง {dev} ไม่ได้" + (f" — ถูกใช้อยู่โดย {', '.join(users)}" if users else "")
        self.cap = cap
        self.cam = CameraThread(cap, self.work, (self.W, self.H))
        self.seg = SegmentThread(self.cam, self.models)
        self.gest = GestureThread(self.cam, self.models)
        for th in (self.cam, self.seg, self.gest):
            th.start()
        self.seq, self.gesture_since = 0, None
        self.pending.clear()
        return None

    def stop(self) -> None:
        if self.cam is None:
            return
        self.cam.running = False
        with self.cam.cond:
            self.cam.cond.notify_all()
        for th in (self.cam, self.seg, self.gest):
            th.join(timeout=2)
        self.cap.release()
        self.cap = self.cam = self.seg = self.gest = None
        self.pending.clear()

    def close(self) -> None:
        self.stop()
        self.render_pool.shutdown(wait=False, cancel_futures=True)

    def message(self, text: str) -> None:
        self.bg.message, self.bg.message_until = text, time.monotonic() + 3
        if self.bg.on_message:
            self.bg.on_message(text)

    def do_warp(self) -> None:
        if self.bg.image is None or self.bg.capturing:
            self.message("Capture a background first (B)")
            return
        if self.seg is not None and self.seg.mask is not None:
            self.warp.trigger(self.seg.mask, (self.H, self.W))
            self.last_warp = time.monotonic()

    def step(self) -> np.ndarray | None:
        """รอเฟรมใหม่จากกล้อง แล้วคืนภาพที่จะส่งออก (ช้ากว่ากล้อง 1 เฟรม) หรือ None"""
        seq, frame, small = self.cam.wait_new(self.seq)
        if seq == self.seq or frame is None or self.seg.mask is None:
            return None
        self.seq = seq
        t0 = self.t0 = time.monotonic()
        mask_small = self.seg.mask
        self.bg.update(frame, mask_small, self.warp.warped)

        # ---- ท่าทาง (ผลจาก GestureThread) — ต้องค้างท่าไว้ GESTURE_HOLD_SEC
        if self.gestures_enabled and self.gest.state.active:
            self.gesture_since = self.gesture_since or t0
            if (t0 - self.gesture_since >= GESTURE_HOLD_SEC and t0 - self.last_warp > GESTURE_COOLDOWN_SEC
                    and not self.warp.animating):
                self.do_warp()
                self.gesture_since = None
        else:
            self.gesture_since = None

        # ---- ภาพที่ส่งออก (สิ่งที่คนในประชุมเห็น)
        ph = self.warp.phase()
        bg = self.bg.image
        if bg is None:
            self.pending.append(frame)
        elif ph is None:
            self.pending.append(bg if self.warp.warped else frame)
        else:
            self.pending.append(self.render_pool.submit(self.warp.render, frame, small, bg, mask_small, *ph))
        if len(self.pending) < 2:
            return None
        item = self.pending.popleft()
        return item.result() if isinstance(item, Future) else item


def camera_src(arg: str):
    return int(arg) if arg.isdigit() else arg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="index หรือ path ของกล้องจริง (default 0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--vcam", action="store_true", help="ส่งภาพออกเป็นกล้องเสมือน (ต้องมี v4l2loopback)")
    ap.add_argument("--vcam-device", default="/dev/video10")
    ap.add_argument("--service", action="store_true",
                    help="รันเบื้องหลังแบบกล้องจริง: ไม่มีหน้าต่าง, เปิดกล้องจริงเฉพาะตอนมีแอปใช้ Warp Cam")
    ap.add_argument("--idle-grace", type=float, default=3.0,
                    help="(service) ปิดกล้องจริงหลังไม่มีแอปใช้นานกี่วินาที")
    ap.add_argument("--no-mirror", action="store_true", help="ไม่กลับซ้ายขวาในพรีวิว")
    ap.add_argument("--headless", type=float, default=0,
                    help="ไม่เปิดหน้าต่าง รันกี่วินาทีแล้วพิมพ์สถิติ fps (ใช้ทดสอบ)")
    ap.add_argument("--bench", type=float, default=0,
                    help="เปิดหน้าต่างปกติ แต่ปิดเองหลังกี่วินาทีแล้วพิมพ์สถิติ fps")
    ap.add_argument("--auto-warp", action="store_true", help="(ทดสอบ) วาร์ปออก/กลับเองทุก 2 วิ")
    args = ap.parse_args()

    cv2.setNumThreads(4)  # กันแย่ง CPU กับเธรดของ MediaPipe
    if args.service:
        return run_service(args)

    size = (args.width, args.height)
    W, H = size
    bg, warp = Background(), Warp()
    pipe = Pipeline(Models(), bg, warp, size)
    err = pipe.start(camera_src(args.camera))
    if err:
        raise SystemExit(err + "\nถ้า service กำลังรันอยู่ ให้หยุดก่อน: systemctl --user stop warp-cam")
    print(f"camera -> {W}x{H}, work {pipe.work[0]}x{pipe.work[1]}")

    vcam = None
    if args.vcam:
        vcam = open_vcam(args.vcam_device, size)
        print(f"virtual camera: {vcam.device}")

    if bg.load(size):
        pipe.message("Loaded saved background (B = capture new)")
    else:
        bg.request_capture()  # ยังไม่เคยถ่าย -> ถ่ายพื้นหลังตอนเปิดโปรแกรม

    debug = False
    fps_meter = FpsMeter()
    proc_ms = 0.0
    stats: list[tuple[float, float, bool]] = []   # (เวลาระหว่างเฟรม, เวลาประมวลผล, กำลังวาร์ป)
    started = time.monotonic()
    next_auto = started + 6
    last_frame_t = started

    buttons = [Button("[B] New BG", (12, 12, 150, 46)), Button("[W] Warp", (160, 12, 270, 46))]
    clicks: list[tuple[int, int]] = []
    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, W, H)
        cv2.setMouseCallback(WINDOW, lambda e, x, y, *_: clicks.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)

    while True:
        out = pipe.step()
        if out is None:
            if not args.headless:
                cv2.waitKey(1)
            continue
        t0 = pipe.t0
        if args.auto_warp and t0 >= next_auto and bg.image is not None:
            pipe.do_warp()
            next_auto = t0 + 2
        if vcam is not None:
            vcam.send(out)

        fps = fps_meter.tick()
        if args.headless or args.bench:
            stats.append((t0 - last_frame_t, proc_ms, warp.animating))
            last_frame_t = t0
            if t0 - started > (args.headless or args.bench):
                break
        if args.headless:
            proc_ms = (time.monotonic() - t0) * 1000
            continue

        # ---- preview (มี UI ทับ ไม่ถูกส่งออก)
        g = pipe.gest.state
        view = cv2.flip(out, 1) if not args.no_mirror else out.copy()
        sx = W / pipe.work[0]
        if debug:
            def mx(x):  # พิกัดหลัง mirror
                return int(W - x) if not args.no_mirror else int(x)
            if g.box:
                x0, y0, x1, y1 = (int(v * sx) for v in g.box)
                cv2.rectangle(view, (mx(x0), y0), (mx(x1), y1), (0, 255, 255), 2)
            for x, y in g.tips:
                cv2.circle(view, (mx(x * W), int(y * H)), 6, (0, 255, 0), -1)
        for b in buttons:
            b.draw(view)
        now = time.monotonic()
        if bg.countdown_until is not None:
            draw_center_text(view, str(int(bg.countdown_until - now) + 1))
            draw_status(view, "Step out of frame - capturing background...", y=H // 2 + 70)
        elif bg.capturing:
            draw_center_text(view, "SNAP", scale=2.0)
        if pipe.gesture_since is not None:
            prog = min((now - pipe.gesture_since) / GESTURE_HOLD_SEC, 1.0)
            cv2.rectangle(view, (12, 56), (12 + int(258 * prog), 64), (255, 230, 200), -1)
        if now < bg.message_until:
            draw_status(view, bg.message, y=H - 40, color=(180, 255, 180))
        state = "WARPED" if warp.warped else "visible"
        info = f"{fps:4.1f} fps | {state} | {'vcam ON' if vcam else 'preview'} | D=debug Q=quit"
        if debug:
            info += f" | main {proc_ms:.0f}ms seg {pipe.seg.ms:.0f}ms gesture {pipe.gest.ms:.0f}ms"
        draw_status(view, info, color=(255, 255, 255) if fps >= 28 else (120, 200, 255))
        cv2.imshow(WINDOW, view)
        proc_ms = (time.monotonic() - t0) * 1000

        # ---- input
        key = cv2.waitKey(1) & 0xFF
        while clicks:
            x, y = clicks.pop()
            if buttons[0].hit(x, y):
                bg.request_capture()
            elif buttons[1].hit(x, y):
                pipe.do_warp()
        if key in (ord("q"), 27):
            break
        if key == ord("b"):
            bg.request_capture()
        elif key == ord("w"):
            pipe.do_warp()
        elif key == ord("d"):
            debug = not debug
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    seg_ms, gest_ms = pipe.seg.ms, pipe.gest.ms
    pipe.close()
    if vcam is not None:
        vcam.close()
    if stats:
        gaps = np.array([s[0] for s in stats[30:]]) * 1000
        procs = np.array([s[1] for s in stats[30:]])
        print(f"frames {len(stats)}  avg fps {1000 / gaps.mean():.1f}  "
              f"gap p50 {np.percentile(gaps, 50):.0f}ms p95 {np.percentile(gaps, 95):.0f}ms max {gaps.max():.0f}ms")
        print(f"main proc p50 {np.percentile(procs, 50):.1f}ms p95 {np.percentile(procs, 95):.1f}ms max {procs.max():.1f}ms")
        anim = np.array([s[2] for s in stats[30:]])
        for name, sel in (("warp frames", anim), ("normal frames", ~anim)):
            if sel.any():
                print(f"  {name:13s} n={sel.sum():4d} proc p50 {np.percentile(procs[sel], 50):.1f}ms "
                      f"p95 {np.percentile(procs[sel], 95):.1f}ms max {procs[sel].max():.1f}ms")
        print(f"seg {seg_ms:.0f}ms  gesture {gest_ms:.0f}ms")
    cv2.destroyAllWindows()


# ---------------------------------------------------------------- service (กล้องจริงเบื้องหลัง)
def open_vcam(device: str, size: tuple[int, int]):
    import pyvirtualcam
    if not Path(device).exists():
        raise SystemExit(f"ไม่พบกล้องเสมือน {device} — ติดตั้งก่อนด้วย ./setup_vcam.sh (ต้องใช้ sudo, ทำครั้งเดียว)")
    try:
        return pyvirtualcam.Camera(width=size[0], height=size[1], fps=30, device=device,
                                   fmt=pyvirtualcam.PixelFormat.BGR)
    except RuntimeError as e:
        users = camera_users(device)
        raise SystemExit(f"เปิดกล้องเสมือน {device} ไม่ได้: {e}"
                         + (f"\nถูกใช้อยู่โดย {', '.join(users)}" if users else ""))


def notify(text: str) -> None:
    """แจ้งเตือนบนเดสก์ท็อป (โหมด service ไม่มีหน้าต่าง)"""
    import subprocess
    print(text, flush=True)
    try:
        subprocess.Popen(["notify-send", "-a", "Warp Cam", "-t", "3000", "Warp Cam", text],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def placeholder(size: tuple[int, int], text: str) -> np.ndarray:
    W, H = size
    img = np.full((H, W, 3), (38, 30, 28), np.uint8)
    for i, (t, sc, col) in enumerate((("Warp Cam", 2.0, (255, 230, 200)), (text, 0.9, (200, 200, 200)))):
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_DUPLEX, sc, 2)
        cv2.putText(img, t, ((W - tw) // 2, H // 2 - 10 + i * 60), cv2.FONT_HERSHEY_DUPLEX, sc, col, 2, cv2.LINE_AA)
    return img


class ConsumerWatcher(threading.Thread):
    """ตรวจทุก 1 วิ ว่ามีโปรแกรมอื่นเปิดกล้องเสมือนอยู่ไหม (สแกน /proc ~30ms จึงแยกเธรด)"""

    def __init__(self, device: str) -> None:
        super().__init__(daemon=True)
        self.device = device
        self.users: list[str] = []

    def run(self) -> None:
        while True:
            self.users = camera_users(self.device)
            time.sleep(1.0)


def ensure_pipewire_node(device: str) -> bool:
    """ถ้า PipeWire ยังไม่รู้จักกล้องเสมือน ให้ WirePlumber สแกนใหม่ คืน True ถ้าสั่ง restart

    ต้องเรียกหลังส่งภาพออกกล้องเสมือนแล้ว: v4l2loopback (exclusive_caps=1) จะประกาศตัวเป็นกล้อง
    ก็ต่อเมื่อมีภาพ ถ้า WirePlumber สแกนตอนยังไม่มีภาพจะข้ามไปและไม่สแกนซ้ำ ทำให้โปรแกรมที่เลือกกล้อง
    ผ่าน PipeWire (Zen/Firefox, Discord) มองไม่เห็น Warp Cam ส่วน Chrome เปิด /dev/video* ตรงจึงไม่โดน
    node ที่ได้จะค้างอยู่จนรีบูต จึง restart แค่ครั้งแรกหลังบูต (เสียงสะดุด ~1 วิ)
    (ลองสร้าง node เองด้วย `pw-cli create-node` แล้ว แต่ดึงภาพจาก node นั้นไม่ได้ จึงใช้วิธีนี้)
    """
    import json
    import subprocess
    try:
        dump = json.loads(subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=5).stdout or "[]")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False
    for o in dump:
        props = (o.get("info") or {}).get("props") or {}
        if props.get("api.v4l2.path") == device and o.get("type", "").endswith("Node"):
            return False
    print("PipeWire has no Warp Cam node -> restarting wireplumber", flush=True)
    subprocess.run(["systemctl", "--user", "restart", "wireplumber"], capture_output=True)
    return True


def run_service(args) -> None:
    """กล้องเสมือนที่พร้อมใช้ตลอด:
    - ส่งภาพรอ (placeholder) ตลอดเวลา เพื่อให้ทุกแอปเห็น "Warp Cam" เป็นกล้องตั้งแต่เปิดแอป
    - มีแอปเปิด Warp Cam -> เปิดกล้องจริง + ตรวจจับ + เอฟเฟกต์
    - ไม่มีใครใช้นาน idle_grace วิ -> ปิดกล้องจริง (แอปอื่นใช้กล้องจริงได้, ไม่กิน CPU)

    ควบคุมด้วย signal:  SIGUSR1 = ถ่ายพื้นหลังใหม่ (เปิดกล้องจริงชั่วคราวถ้าไม่มีแอปใช้),  SIGUSR2 = วาร์ปออก/กลับ
        systemctl --user kill -s USR1 warp-cam
    """
    import signal

    size = (args.width, args.height)
    src = camera_src(args.camera)
    models = Models()
    bg, warp = Background(), Warp()
    bg.on_message = notify
    pipe = Pipeline(models, bg, warp, size)
    if not bg.load(size):
        print("no saved background yet — send SIGUSR1 while Warp Cam is in use to capture one", flush=True)

    vcam = open_vcam(args.vcam_device, size)
    print(f"service: virtual camera {vcam.device} ready, real camera {src} idle", flush=True)
    idle_img = placeholder(size, "starting camera...")
    busy_img = placeholder(size, "real camera is busy in another app")

    requests = {"bg": False, "warp": False, "stop": False}
    signal.signal(signal.SIGUSR1, lambda *_: requests.__setitem__("bg", True))
    signal.signal(signal.SIGUSR2, lambda *_: requests.__setitem__("warp", True))
    signal.signal(signal.SIGTERM, lambda *_: requests.__setitem__("stop", True))
    signal.signal(signal.SIGINT, lambda *_: requests.__setitem__("stop", True))

    watcher = ConsumerWatcher(args.vcam_device)
    watcher.start()
    vcam.send(idle_img)
    threading.Timer(2.0, ensure_pipewire_node, args=(args.vcam_device,)).start()

    last_consumer = 0.0
    next_retry = 0.0
    last_err = ""
    while not requests["stop"]:
        now = time.monotonic()
        if watcher.users:
            last_consumer = now
        want = (bool(watcher.users) or (pipe.running and now - last_consumer < args.idle_grace)
                or requests["bg"] or bg.capturing)   # ถ่ายพื้นหลัง: เปิดกล้องจริงชั่วคราวได้แม้ไม่มีแอปใช้

        if want and not pipe.running and now >= next_retry:
            err = pipe.start(src)
            if err:
                if err != last_err:
                    notify(err)
                last_err, next_retry = err, now + 3
            else:
                last_err = ""
                warp.warped, warp.start = False, None   # เริ่มการใช้งานใหม่แบบมองเห็นตัวเสมอ
                print(f"active: used by {', '.join(watcher.users)}", flush=True)
        elif not want and pipe.running:
            pipe.stop()
            print("idle: real camera released", flush=True)

        if requests["bg"]:
            requests["bg"] = False
            if pipe.running:
                bg.request_capture()
                last_consumer = now   # อยู่ต่อจนถ่ายเสร็จ แล้วค่อยปิดตาม idle_grace
                notify(f"Capturing background in {BG_COUNTDOWN_SEC:.0f}s — step out of frame")
            else:
                notify(f"Can't capture background: {last_err or 'camera not available'}")
        if requests["warp"]:
            requests["warp"] = False
            if pipe.running:
                pipe.do_warp()
            else:
                notify("No app is using Warp Cam right now — open it in Discord/Meet first")

        if pipe.running:
            out = pipe.step()
            if out is not None:
                vcam.send(out)
        else:
            vcam.send(busy_img if last_err else idle_img)
            time.sleep(0.2)   # ภาพรอส่งช้า ๆ ก็พอ (5 fps) ประหยัด CPU

    pipe.close()
    vcam.close()
    print("service stopped", flush=True)


if __name__ == "__main__":
    main()
