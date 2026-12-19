"""ส่วนเฉพาะ Windows: เปิดกล้องจริงด้วย Media Foundation, ส่งภาพออกผ่านกล้องเสมือนของ OBS

ยังไม่ได้ทดสอบบนเครื่อง Windows จริง
"""

from __future__ import annotations

import cv2

from core.backend import Backend, open_obs_vcam


class WindowsBackend(Backend):
    os_name = "Windows"
    camera_api = cv2.CAP_MSMF
    vcam_name = "OBS Virtual Camera"
    camera_hint = ("ถ้ากล้องเปิดอยู่ในโปรแกรมอื่น ให้ปิดก่อน / ถ้ามีหลายกล้องลอง --camera 1 "
                   "/ ตรวจสิทธิ์กล้อง: Settings → Privacy & security → Camera → เปิดให้แอปเดสก์ท็อปใช้กล้อง")

    def open_vcam(self, size):
        return open_obs_vcam(size)
