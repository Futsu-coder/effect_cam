"""ส่วนเฉพาะ macOS: เปิดกล้องจริงด้วย AVFoundation, ส่งภาพออกผ่านกล้องเสมือนของ OBS

ยังไม่ได้ทดสอบบนเครื่อง Mac จริง
"""

from __future__ import annotations

import cv2

from core.backend import Backend, open_obs_vcam


class MacBackend(Backend):
    os_name = "macOS"
    camera_api = cv2.CAP_AVFOUNDATION
    vcam_name = "OBS Virtual Camera"
    camera_hint = ("ตรวจสิทธิ์กล้อง: System Settings → Privacy & Security → Camera → อนุญาต Terminal "
                   "(หรือโปรแกรมที่ใช้รันคำสั่ง) แล้วเปิด webcam ใหม่")

    def open_vcam(self, size):
        return open_obs_vcam(size)
