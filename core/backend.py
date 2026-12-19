"""ส่วนที่ต่างกันในแต่ละ OS — แต่ละโฟลเดอร์ OS (linux/, windows/, mac/) สืบทอด Backend แล้วแก้เฉพาะที่ต่าง

core/ เรียกผ่าน interface นี้อย่างเดียว จึงไม่ต้องรู้ว่ากำลังรันบน OS ไหน
"""

from __future__ import annotations

import sys

import cv2
import numpy as np


class VcamError(Exception):
    """เปิดกล้องเสมือนไม่ได้ ข้อความเป็นภาษาคน บอกวิธีแก้ (แสดงใน banner ของ webcam)"""


class Backend:
    os_name = "?"
    camera_api: int = cv2.CAP_ANY       # วิธีที่ OpenCV ใช้เปิดกล้องจริง
    camera_fourcc: str | None = None    # ฟอร์แมตที่ขอจากกล้องจริง (None = ค่าเริ่มต้นของกล้อง)
    camera_hint = ""                    # เปิดกล้องจริงไม่ได้ ให้บอกผู้ใช้เพิ่มว่าอะไร (เช่น สิทธิ์กล้องบน Mac)
    vcam_name = "Warp Cam"              # ชื่อกล้องที่ผู้ใช้เลือกในโปรแกรมประชุม

    def open_vcam(self, size: tuple[int, int]):
        """คืน object ที่มี .send(bgr) / .close() หรือ raise VcamError"""
        raise VcamError("OS นี้ยังไม่มีกล้องเสมือน — ใช้ได้แค่พรีวิว")

    def make_watcher(self):
        """คืน object ที่มี .users (รายชื่อโปรแกรมที่เปิดกล้องเสมือนอยู่) หรือ None ถ้า OS นี้ตรวจไม่ได้

        None = ถือว่ามีโปรแกรมประชุมใช้ตลอด (เปิดกล้องจริงค้างไว้ตลอดที่ webcam เปิด)
        """
        return None

    def after_first_frame(self) -> str | None:
        """เรียกหลังส่งภาพแรกเข้ากล้องเสมือน (เธรดแยก) คืนข้อความแจ้งผู้ใช้ หรือ None"""
        return None

    def camera_users(self, src) -> list[str]:
        """โปรแกรมอื่นที่จองกล้องจริงอยู่ (ถ้า OS นี้ตรวจได้)"""
        return []

    def camera_label(self, src) -> str:
        return f"#{src}"


class _RgbAdapter:
    """ห่อกล้องเสมือนที่รับแค่ RGB ให้ส่ง BGR ได้เหมือนเดิม"""

    def __init__(self, cam) -> None:
        self.cam = cam

    def send(self, bgr: np.ndarray) -> None:
        self.cam.send(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def close(self) -> None:
        self.cam.close()


def open_obs_vcam(size: tuple[int, int]):
    """ส่งภาพเข้ากล้องเสมือนของ OBS (Windows / Mac) — ในโปรแกรมประชุมจะเห็นชื่อ "OBS Virtual Camera"

    ต้องติดตั้ง OBS Studio และกด Start Virtual Camera ใน OBS หนึ่งครั้ง (ให้ระบบลงทะเบียนกล้อง)
    """
    try:
        import pyvirtualcam
    except ImportError as e:
        raise VcamError("ไม่พบไลบรารี pyvirtualcam — ติดตั้งด้วย pip install -r requirements.txt") from e
    W, H = size
    try:
        try:
            return pyvirtualcam.Camera(width=W, height=H, fps=30, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")
        except ValueError:   # บางเวอร์ชันรับแค่ RGB
            return _RgbAdapter(pyvirtualcam.Camera(width=W, height=H, fps=30, backend="obs"))
    except RuntimeError as e:
        raise VcamError(
            "ยังเปิดกล้องเสมือนของ OBS ไม่ได้ จึงใช้ได้แค่พรีวิว\n"
            "1) ติดตั้ง OBS Studio (ฟรี: obsproject.com)\n"
            "2) เปิด OBS กด \"Start Virtual Camera\" หนึ่งครั้ง แล้วกด Stop และปิด OBS\n"
            f"3) ปิดแล้วเปิด webcam ใหม่\n({e})"
        ) from e


def load_backend() -> Backend:
    """เลือก Backend ตาม OS ที่รันอยู่ (ใช้ใน core/bench.py — ตัวรันหลักเลือกเองจากโฟลเดอร์ OS)"""
    if sys.platform.startswith("linux"):
        from linux.backend import LinuxBackend
        return LinuxBackend()
    if sys.platform == "win32":
        from windows.backend import WindowsBackend
        return WindowsBackend()
    if sys.platform == "darwin":
        from mac.backend import MacBackend
        return MacBackend()
    return Backend()
