"""Warp Cam Viewer — หน้าต่างดูภาพจากกล้องเสมือน Warp Cam (/dev/video10) คู่กับ service

ไม่แตะกล้องจริงเลย อ่านแค่ภาพที่ service ส่งออก (ภาพเดียวกับที่คนในประชุมเห็น)
จึงเปิดพร้อม Discord/Meet ได้ไม่ชนกัน

ปุ่มลัด:
    B / ปุ่ม "New BG"   สั่ง service ถ่ายพื้นหลังใหม่ (นับ 3 วิ แล้วเดินออกจากกล้อง)
    W / ปุ่ม "Warp"     สั่ง service วาร์ปออก/กลับ
    M                   กลับซ้าย-ขวา (mirror) เฉพาะในหน้าต่างนี้
    Q / Esc             ปิดหน้าต่าง (service ยังรันต่อ)

รัน:  .venv/bin/python linux/viewer.py
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import threading
import time

import cv2
import numpy as np

WINDOW = "Warp Cam Viewer"
SERVICE = "warp-cam"
BG_COUNTDOWN_SEC = 3


def service_pid() -> int | None:
    try:
        out = subprocess.run(["systemctl", "--user", "show", "-p", "MainPID", "--value", SERVICE],
                             capture_output=True, text=True, timeout=3).stdout.strip()
        pid = int(out or 0)
        return pid or None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def send(sig: int) -> str:
    pid = service_pid()
    if pid is None:
        return "service is not running: systemctl --user start warp-cam"
    try:
        os.kill(pid, sig)
        return ""
    except OSError as e:
        return f"cannot signal service: {e}"


class Reader(threading.Thread):
    """อ่านภาพจาก Warp Cam ตลอด (เปิดใหม่เองถ้าหลุด เช่น ตอน service รีสตาร์ท)"""

    def __init__(self, device: str) -> None:
        super().__init__(daemon=True)
        self.device = device
        self.frame: np.ndarray | None = None
        self.t_frame = 0.0
        self.running = True
        self.fps = 0.0

    def run(self) -> None:
        while self.running:
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not cap.isOpened():
                time.sleep(1)
                continue
            n, t = 0, time.monotonic()
            while self.running:
                ok, f = cap.read()
                if not ok:
                    break
                self.frame, self.t_frame = f, time.monotonic()
                n += 1
                if self.t_frame - t >= 1:
                    self.fps, n, t = n / (self.t_frame - t), 0, self.t_frame
            cap.release()
            time.sleep(0.5)


BUTTONS = {"bg": ("[B] New BG", (12, 12, 150, 46)), "warp": ("[W] Warp", (160, 12, 270, 46))}


def draw_button(img, label, rect) -> None:
    x0, y0, x1, y1 = rect
    cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 40), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (230, 230, 230), 1)
    cv2.putText(img, label, (x0 + 10, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def text(img, s, org, scale=0.6, color=(255, 255, 255), thick=1) -> None:
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="/dev/video10")
    ap.add_argument("--no-mirror", action="store_true")
    args = ap.parse_args()

    reader = Reader(args.device)
    reader.start()
    mirror = not args.no_mirror
    clicks: list[tuple[int, int]] = []
    message, message_until = "", 0.0
    countdown_until: float | None = None

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)
    cv2.setMouseCallback(WINDOW, lambda e, x, y, *_: clicks.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)

    def act(what: str) -> None:
        nonlocal message, message_until, countdown_until
        err = send(signal.SIGUSR1 if what == "bg" else signal.SIGUSR2)
        if err:
            message, message_until = err, time.monotonic() + 4
        elif what == "bg":
            countdown_until = time.monotonic() + BG_COUNTDOWN_SEC

    while True:
        now = time.monotonic()
        f = reader.frame
        if f is None or now - reader.t_frame > 2:
            view = np.full((720, 1280, 3), (38, 30, 28), np.uint8)
            hint = ("waiting for Warp Cam... (is the service running?)" if service_pid()
                    else "service is not running: systemctl --user start warp-cam")
            text(view, hint, (40, 370), 0.8, (200, 200, 200))
        else:
            view = cv2.flip(f, 1) if mirror else f.copy()
        H, W = view.shape[:2]

        for label, rect in BUTTONS.values():
            draw_button(view, label, rect)
        if countdown_until is not None:
            left = countdown_until - now
            if left > 0:
                s = str(int(left) + 1)
                (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, 3, 4)
                text(view, "Step out of frame", ((W - 260) // 2, H // 2 + 80), 0.9)
                cv2.putText(view, s, ((W - tw) // 2, (H + th) // 2), cv2.FONT_HERSHEY_DUPLEX, 3, (0, 0, 0), 9, cv2.LINE_AA)
                cv2.putText(view, s, ((W - tw) // 2, (H + th) // 2), cv2.FONT_HERSHEY_DUPLEX, 3, (255, 255, 255), 4, cv2.LINE_AA)
            elif left > -1.5:
                text(view, "SNAP", ((W - 90) // 2, H // 2), 1.5, thick=3)
            else:
                countdown_until = None
        if now < message_until:
            text(view, message, (12, H - 40), 0.6, (120, 200, 255))
        text(view, f"{reader.fps:4.1f} fps | Warp Cam output (what others see) | M=mirror Q=quit", (12, H - 15))
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(15) & 0xFF
        while clicks:
            x, y = clicks.pop()
            for what, (_, (x0, y0, x1, y1)) in BUTTONS.items():
                if x0 <= x <= x1 and y0 <= y <= y1:
                    act(what)
        if key in (ord("q"), 27):
            break
        if key == ord("b"):
            act("bg")
        elif key == ord("w"):
            act("warp")
        elif key == ord("m"):
            mirror = not mirror
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    reader.running = False
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
