"""ส่วนเฉพาะ Linux: กล้องเสมือน v4l2loopback (/dev/video10), ดูว่าใครใช้กล้องจาก /proc, แก้ PipeWire"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import cv2

from core.backend import Backend, VcamError

VCAM_DEVICE = "/dev/video10"


def camera_users(dev: str) -> list[str]:
    """ชื่อโปรแกรมอื่นที่เปิดอุปกรณ์กล้องนี้ค้างอยู่ (อ่านจาก /proc)"""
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


def open_vcam(device: str, size: tuple[int, int]):
    import pyvirtualcam
    if not Path(device).exists():
        raise VcamError(f"ไม่พบกล้องเสมือน {device} — รัน ./linux/setup_vcam.sh หนึ่งครั้ง (ต้องใช้ sudo)")
    try:
        return pyvirtualcam.Camera(width=size[0], height=size[1], fps=30, device=device,
                                   fmt=pyvirtualcam.PixelFormat.BGR)
    except RuntimeError as e:
        users = camera_users(device)
        raise VcamError(f"เปิดกล้องเสมือน {device} ไม่ได้: {e}"
                        + (f"\nถูกใช้อยู่โดย {', '.join(users)}" if users else "")) from e


def notify(text: str) -> None:
    """แจ้งเตือนบนเดสก์ท็อป (โหมด service ไม่มีหน้าต่าง)"""
    print(text, flush=True)
    try:
        subprocess.Popen(["notify-send", "-a", "Warp Cam", "-t", "3000", "Warp Cam", text],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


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


class LinuxBackend(Backend):
    os_name = "Linux"
    camera_api = cv2.CAP_V4L2
    camera_fourcc = "MJPG"   # เหมือนที่ใช้มาตั้งแต่แรกบนเครื่องผู้พัฒนา
    vcam_name = "Warp Cam"

    def __init__(self, device: str = VCAM_DEVICE) -> None:
        self.device = device

    def open_vcam(self, size):
        return open_vcam(self.device, size)

    def make_watcher(self):
        w = ConsumerWatcher(self.device)
        w.start()
        return w

    def after_first_frame(self):
        if ensure_pipewire_node(self.device):
            return "เปิดให้ Zen/Discord เห็น Warp Cam แล้ว (เสียงอาจสะดุดแป๊บเดียว)"
        return None

    def camera_label(self, src) -> str:
        return f"/dev/video{src}" if isinstance(src, int) else str(src)

    def camera_users(self, src) -> list[str]:
        return camera_users(self.camera_label(src))
