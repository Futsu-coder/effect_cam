"""เอฟเฟกต์วาร์ป: แตะหน้าผากด้วยนิ้วชี้+นิ้วกลาง แล้วตัวหายไปแบบเส้นแสงการ์ตูน

Pipeline (core/pipeline.py) ใช้เอฟเฟกต์ผ่าน: trigger(), phase(), render(), warped, animating
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import cv2
import numpy as np

WARP_DURATION_SEC = 0.75
GLOW_COLOR = np.array([255, 230, 200], np.float32)  # BGR ฟ้าเงินแบบ Ultra Instinct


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
