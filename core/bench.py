"""ทดสอบความเร็ว/ความลื่นของ pipeline (แผนทดสอบ S1-S3 ใน CLAUDE.md) ใช้ได้ทุก OS

    .venv/bin/python core/bench.py --headless 60 --auto-warp      # ไม่เปิดหน้าต่าง 60 วิ วาร์ปเองทุก 2 วิ
    .venv/bin/python core/bench.py --bench 60 --vcam --auto-warp  # มีหน้าต่าง + ส่งออกกล้องเสมือนจริง
    .venv/bin/python core/bench.py                                # หน้าต่าง OpenCV แบบง่าย (ไม่มี UI)

ปุ่มลัดในหน้าต่าง:  B ถ่ายพื้นหลัง · W วาร์ป · D debug · Q/Esc ออก
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core.backend import VcamError, load_backend  # noqa: E402
from core.pipeline import (GESTURE_HOLD_SEC, Background, FpsMeter, Models, Pipeline,  # noqa: E402
                           camera_src)
from effects.warp import Warp  # noqa: E402

WINDOW = "Warp Cam"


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



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="index หรือ path ของกล้องจริง (default 0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--vcam", action="store_true", help="ส่งภาพออกกล้องเสมือนของ OS นี้ด้วย")
    ap.add_argument("--no-mirror", action="store_true", help="ไม่กลับซ้ายขวาในพรีวิว")
    ap.add_argument("--headless", type=float, default=0,
                    help="ไม่เปิดหน้าต่าง รันกี่วินาทีแล้วพิมพ์สถิติ fps (ใช้ทดสอบ)")
    ap.add_argument("--bench", type=float, default=0,
                    help="เปิดหน้าต่างปกติ แต่ปิดเองหลังกี่วินาทีแล้วพิมพ์สถิติ fps")
    ap.add_argument("--auto-warp", action="store_true", help="(ทดสอบ) วาร์ปออก/กลับเองทุก 2 วิ")
    args = ap.parse_args()

    cv2.setNumThreads(4)  # กันแย่ง CPU กับเธรดของ MediaPipe
    size = (args.width, args.height)
    W, H = size
    backend = load_backend()
    bg, warp = Background(), Warp()
    pipe = Pipeline(Models(), bg, warp, size, backend)
    err = pipe.start(camera_src(args.camera))
    if err:
        raise SystemExit(err + "\nถ้า webcam หรือ service เปิดอยู่ ให้ปิดก่อน")
    print(f"camera -> {W}x{H}, work {pipe.work[0]}x{pipe.work[1]}")

    vcam = None
    if args.vcam:
        try:
            vcam = backend.open_vcam(size)
        except VcamError as e:
            raise SystemExit(str(e))
        print(f"virtual camera: {backend.vcam_name}")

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


if __name__ == "__main__":
    main()
