"""webcam โหมดเบื้องหลัง (Linux, systemd user service) — ไม่มีหน้าต่าง

ติดตั้งด้วย ./linux/install_service.sh  หรือรันเอง:  .venv/bin/python linux/service.py
ดูภาพ/สั่งงานระหว่างรันด้วย linux/viewer.py
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from core.pipeline import BG_COUNTDOWN_SEC, Background, Models, Pipeline, camera_src, placeholder  # noqa: E402
from effects.warp import Warp  # noqa: E402
from linux.backend import VCAM_DEVICE, ConsumerWatcher, LinuxBackend, ensure_pipewire_node, notify, open_vcam  # noqa: E402
from core.backend import VcamError  # noqa: E402


def run_service(args) -> None:
    """กล้องเสมือนที่พร้อมใช้ตลอด:
    - ส่งภาพรอ (placeholder) ตลอดเวลา เพื่อให้ทุกแอปเห็น "Warp Cam" เป็นกล้องตั้งแต่เปิดแอป
    - มีแอปเปิด Warp Cam -> เปิดกล้องจริง + ตรวจจับ + เอฟเฟกต์
    - ไม่มีใครใช้นาน idle_grace วิ -> ปิดกล้องจริง (แอปอื่นใช้กล้องจริงได้, ไม่กิน CPU)

    ควบคุมด้วย signal:  SIGUSR1 = ถ่ายพื้นหลังใหม่ (เปิดกล้องจริงชั่วคราวถ้าไม่มีแอปใช้),  SIGUSR2 = วาร์ปออก/กลับ
        systemctl --user kill -s USR1 warp-cam
    """


    size = (args.width, args.height)
    src = camera_src(args.camera)
    models = Models()
    bg, warp = Background(), Warp()
    bg.on_message = notify
    pipe = Pipeline(models, bg, warp, size, LinuxBackend(args.vcam_device))
    if not bg.load(size):
        print("no saved background yet — send SIGUSR1 while Warp Cam is in use to capture one", flush=True)

    try:
        vcam = open_vcam(args.vcam_device, size)
    except VcamError as e:
        raise SystemExit(str(e))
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="index หรือ path ของกล้องจริง (default 0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--vcam-device", default=VCAM_DEVICE)
    ap.add_argument("--idle-grace", type=float, default=3.0, help="ปิดกล้องจริงหลังไม่มีโปรแกรมใช้นานกี่วินาที")
    args = ap.parse_args()
    cv2.setNumThreads(4)  # กันแย่ง CPU กับเธรดของ MediaPipe
    run_service(args)


if __name__ == "__main__":
    main()
