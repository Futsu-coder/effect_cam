"""Pipeline หลัก: กล้องจริง -> แยกคนออกจากฉาก -> ตรวจท่าทาง -> พื้นหลัง -> เอฟเฟกต์

โครงสร้างเธรด (เพื่อให้ได้ 30 fps):
    CameraThread   อ่านกล้องตลอดเวลา เก็บเฟรมล่าสุด
    SegmentThread  แยกคนออกจากฉาก (mask) ทุกเฟรมใหม่
    GestureThread  ตรวจมือ+หน้า หาท่าวาร์ป (~15-20 ครั้ง/วิ พอสำหรับท่าทาง)
    ผู้เรียก        Pipeline.step() ประกอบภาพ + เอฟเฟกต์ ตามจังหวะกล้อง

ไม่มีโค้ดเฉพาะ OS ในไฟล์นี้: เรื่องของแต่ละ OS (วิธีเปิดกล้อง, กล้องเสมือน) ส่งเข้ามาผ่าน Backend (core/backend.py)
"""

from __future__ import annotations

import os
import sys
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent   # โฟลเดอร์โปรเจกต์
MODEL_DIR = ROOT / "models"
MODELS = {
    "selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "blaze_face_short_range.tflite": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
}

GESTURE_HOLD_SEC = 0.5      # ต้องค้างท่านานเท่านี้ถึงจะวาร์ป
GESTURE_COOLDOWN_SEC = 1.5  # กันวาร์ปซ้ำติดกัน
BG_COUNTDOWN_SEC = 3.0
BG_CAPTURE_FRAMES = 20
BG_ADAPT_RATE = 0.03        # ความเร็วที่พื้นหลังตามแสงที่เปลี่ยน
BG_ADAPT_MAX_DIFF = 18      # ปรับเฉพาะพิกเซลที่ต่างจากพื้นหลังน้อยกว่านี้ (0-255)
PERSON_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))  # รัศมี ~25px ที่ภาพเล็ก (~50px ภาพเต็ม)
WORK_WIDTH = 640            # ความกว้างภาพสำหรับตรวจจับและคำนวณเอฟเฟกต์ (เล็กลง = เร็วขึ้น)

# ที่เก็บข้อมูลผู้ใช้ (ภาพพื้นหลัง, lock file) ตามธรรมเนียมของแต่ละ OS
if sys.platform == "win32":
    DATA_DIR = Path(os.environ.get("APPDATA", Path.home())) / "warp_cam"
elif sys.platform == "darwin":
    DATA_DIR = Path.home() / "Library/Application Support/warp_cam"
else:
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


class FpsMeter:
    def __init__(self) -> None:
        self.t, self.n, self.fps = time.monotonic(), 0, 0.0

    def tick(self) -> float:
        self.n += 1
        now = time.monotonic()
        if now - self.t >= 1:
            self.fps, self.t, self.n = self.n / (now - self.t), now, 0
        return self.fps


def open_camera(src, width: int, height: int, api: int = cv2.CAP_ANY,
                fourcc: str | None = None) -> cv2.VideoCapture:
    """api / fourcc มาจาก Backend ของแต่ละ OS (Linux: V4L2 + MJPG, Windows: MSMF, Mac: AVFoundation)"""
    cap = cv2.VideoCapture(src, api)
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    # อย่าตั้ง CAP_PROP_BUFFERSIZE=1 — กล้องนี้จะตกเหลือ 15 fps (CameraThread อ่านเฟรมล่าสุดให้อยู่แล้ว)
    return cap


class Pipeline:
    """กล้องจริง -> ตรวจจับ -> พื้นหลัง/ท่าทาง -> เอฟเฟกต์ ใช้ร่วมกันทั้งโหมดหน้าต่างและโหมด service

    start()/stop() เปิด-ปิดกล้องจริงได้หลายครั้ง (โมเดลโหลดไว้ครั้งเดียว)
    """

    def __init__(self, models: Models, bg: Background, warp, size: tuple[int, int], backend=None) -> None:
        """warp = เอฟเฟกต์ (effects/warp.py), backend = ส่วนเฉพาะ OS (core/backend.py) ไม่ใส่ = ค่ากลาง"""
        from core.backend import Backend
        self.models, self.bg, self.warp = models, bg, warp
        self.backend = backend or Backend()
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
        b = self.backend
        cap = open_camera(src, self.W, self.H, b.camera_api, b.camera_fourcc)
        ok, _ = cap.read()
        if not ok:
            cap.release()
            users = b.camera_users(src)
            return (f"เปิดกล้อง {b.camera_label(src)} ไม่ได้" + (f" — ถูกใช้อยู่โดย {', '.join(users)}" if users else "")
                    + (f"\n{b.camera_hint}" if b.camera_hint and not users else ""))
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


def placeholder(size: tuple[int, int], text: str) -> np.ndarray:
    W, H = size
    img = np.full((H, W, 3), (38, 30, 28), np.uint8)
    for i, (t, sc, col) in enumerate((("Warp Cam", 2.0, (255, 230, 200)), (text, 0.9, (200, 200, 200)))):
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_DUPLEX, sc, 2)
        cv2.putText(img, t, ((W - tw) // 2, H // 2 - 10 + i * 60), cv2.FONT_HERSHEY_DUPLEX, sc, col, 2, cv2.LINE_AA)
    return img
