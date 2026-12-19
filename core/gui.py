"""หน้าต่าง webcam (PySide6) ใช้ร่วมกันทุก OS — ตัวรันของแต่ละ OS เรียก main(backend)

เปิด webcam = กล้องเสมือนพร้อมใช้ในโปรแกรมประชุม (Meet, Discord, Zoom ฯลฯ)
ปิด webcam  = กล้องเสมือนหยุด และปล่อยกล้องจริงคืน
OS ที่ตรวจได้ว่ามีโปรแกรมประชุมใช้อยู่ไหม (Linux) จะปล่อยกล้องจริงคืนระหว่างไม่มีใครใช้ด้วย
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from datetime import datetime

import cv2

# opencv-python ตั้งค่า path ปลั๊กอิน Qt ของตัวเองไว้ — ลบออกเพื่อให้ PySide6 ใช้ของตัวเอง (Wayland)
for _k in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
    os.environ.pop(_k, None)

import numpy as np  # noqa: E402
from PySide6.QtCore import QLockFile, QObject, Qt, QThread, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QFont, QIcon, QImage, QKeySequence, QPixmap, QShortcut  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QCheckBox, QFrame, QHBoxLayout, QLabel, QMainWindow, QProgressBar,
    QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

import core.pipeline as wc  # noqa: E402
from core.backend import Backend, VcamError  # noqa: E402
from effects.warp import Warp  # noqa: E402

APP_ID = "warp-cam"
ICON = wc.ROOT / "assets" / "icon.png"
IDLE_GRACE_SEC = 3.0   # ไม่มีโปรแกรมประชุมใช้ Warp Cam นานเท่านี้ -> ปล่อยกล้องจริงคืน
VCAM_RETRY_SEC = 3.0   # เปิดกล้องเสมือนไม่ได้ -> ลองใหม่ทุกเท่านี้
SIZE = (1280, 720)
PREVIEW_W = 960

ACCENT = "#8fd3ff"
STYLE = f"""
QWidget {{ color: #e6e8ee; font-family: "Noto Sans Thai", "Leelawadee UI", "Thonburi", "Noto Sans", sans-serif; font-size: 14px; }}
QMainWindow, #root {{ background: #14161b; }}
QLabel, QCheckBox {{ background: transparent; }}
#side {{ background: #1b1e25; border-left: 1px solid #2a2e38; }}
#title {{ font-size: 22px; font-weight: 700; color: #ffffff; }}
#pill {{ border-radius: 11px; padding: 3px 12px; font-weight: 600; }}
#muted {{ color: #8a90a0; font-size: 12px; }}
#section {{ color: #8a90a0; font-size: 12px; font-weight: 600; letter-spacing: 1px; }}
#preview {{ background: #0c0d10; border-radius: 10px; }}
#countdown {{ background: transparent; color: white; font-size: 120px; font-weight: 800; }}
#banner {{ background: #3a2a12; color: #ffd28a; border-radius: 8px; padding: 10px; }}
#toast {{ background: #22324a; color: #cfe6ff; border-radius: 8px; padding: 8px 10px; }}
QPushButton {{ background: #262a33; border: 1px solid #343a46; border-radius: 9px; padding: 11px; font-size: 15px; }}
QPushButton:hover {{ background: #2e3340; }}
QPushButton:disabled {{ color: #5b6070; }}
QPushButton#primary {{ background: {ACCENT}; color: #0b1a26; border: none; font-weight: 700; }}
QPushButton#primary:hover {{ background: #b3e2ff; }}
QPushButton#primary:disabled {{ background: #2b3a46; color: #6d7f8c; }}
QCheckBox {{ spacing: 10px; padding: 3px 0; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid #4a5060; border-radius: 4px; background: #1f232b; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QProgressBar {{ background: transparent; border: none; max-height: 6px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
"""


# ---------------------------------------------------------------- worker
class Worker(QObject):
    """รันบน QThread: กล้องจริง -> Pipeline -> Warp Cam + ภาพพรีวิว

    UI ส่งคำสั่งผ่านคิว เพื่อให้ Pipeline ถูกใช้จากเธรดเดียวเท่านั้น
    """

    frame = Signal(QImage)
    status = Signal(dict)
    message = Signal(str)

    def __init__(self, backend: Backend, camera) -> None:
        super().__init__()
        self.backend, self.camera = backend, camera
        self.cmds: queue.Queue = queue.Queue()
        self.running = True
        self.mirror = True
        self.debug = False

    def run(self) -> None:
        st = {"phase": "loading", "fps": 0.0, "vcam": None, "users": [], "cam_error": "",
              "warped": False, "animating": False, "countdown": None, "capturing": False,
              "gesture": None, "bg_time": None}
        self.status.emit(dict(st))

        cv2.setNumThreads(4)
        models = wc.Models()
        bg, warp = wc.Background(), Warp()
        bg.on_message = self.message.emit
        pipe = wc.Pipeline(models, bg, warp, SIZE, self.backend)
        if bg.load(SIZE):
            st["bg_time"] = wc.BG_FILE.stat().st_mtime

        vcam = None
        next_vcam_try = 0.0

        def try_vcam() -> None:
            """เปิดกล้องเสมือน ถ้าไม่ได้ จะลองใหม่ทุก VCAM_RETRY_SEC (เช่น OBS จองไว้อยู่ หรือเพิ่งติดตั้ง OBS)"""
            nonlocal vcam, next_vcam_try, pw_checked
            next_vcam_try = time.monotonic() + VCAM_RETRY_SEC
            try:
                vcam = self.backend.open_vcam(SIZE)
            except VcamError as e:
                st["vcam"] = str(e)
                return
            if isinstance(st["vcam"], str):
                self.message.emit(f"เชื่อมกล้องเสมือน {self.backend.vcam_name} ได้แล้ว")
            st["vcam"] = True
            pw_checked = False

        pw_checked = False
        try_vcam()
        watcher = self.backend.make_watcher()   # None = OS นี้ตรวจไม่ได้ว่าใครใช้ -> เปิดกล้องจริงตลอด

        fps = wc.FpsMeter()
        next_try = 0.0
        last_status = 0.0
        last_bg_mtime = st["bg_time"]
        last_consumer = 0.0
        idle_img = wc.placeholder(SIZE, f"ready - pick {self.backend.vcam_name} in your meeting app")
        busy_img = wc.placeholder(SIZE, "real camera is busy in another app")
        self.pending_bg = False

        def send(img: np.ndarray) -> None:
            nonlocal pw_checked
            if vcam is None:
                return
            vcam.send(img)
            if not pw_checked:   # ส่งภาพแรกแล้ว -> ให้ PipeWire เห็น Warp Cam (Zen/Discord)
                pw_checked = True
                threading.Timer(1.0, self._after_first_frame).start()

        # สองสถานะ: "รอ" = ไม่มีโปรแกรมประชุมเปิด Warp Cam -> ปล่อยกล้องจริงคืน ส่งภาพรอแทน
        #           "ใช้งาน" = มีโปรแกรมประชุมเปิดอยู่ (หรือกำลังถ่ายพื้นหลัง) -> เปิดกล้องจริง + เอฟเฟกต์
        # ไม่มีกล้องเสมือน (vcam None) หรือ OS ตรวจไม่ได้ (watcher None) = เปิดกล้องจริงตลอด
        while self.running:
            now = time.monotonic()
            if vcam is None and now >= next_vcam_try:
                try_vcam()
            users = watcher.users if watcher is not None else None
            if users:
                last_consumer = now
            want = (vcam is None or watcher is None or bool(users) or now - last_consumer < IDLE_GRACE_SEC
                    or self.pending_bg or bg.capturing)

            if want and not pipe.running and now >= next_try:
                err = pipe.start(self.camera)
                st["cam_error"] = err or ""
                next_try = now + 2
                warp.warped, warp.start = False, None   # เริ่มใช้งานใหม่แบบมองเห็นตัวเสมอ
                if not err and self.pending_bg:
                    self.pending_bg = False
                    bg.request_capture()
                    self.message.emit(f"ถ่ายพื้นหลังใน {wc.BG_COUNTDOWN_SEC:.0f} วิ — เดินออกจากกล้อง")
            elif not want and pipe.running:
                pipe.stop()
                st["cam_error"] = ""

            if not pipe.running:
                st["phase"] = "error" if st["cam_error"] else "idle"
                st["fps"] = 0.0
                st["users"] = users
                st["warped"] = st["animating"] = st["capturing"] = False
                st["countdown"] = st["gesture"] = None
                img = busy_img if st["cam_error"] else idle_img
                send(img)
                self.frame.emit(self._preview(img, None))
                self.status.emit(dict(st))
                self._drain(pipe, bg, live=False, reason=st["phase"])
                time.sleep(0.2)   # ภาพรอส่ง 5 fps ก็พอ ประหยัด CPU
                continue

            st["phase"] = "live"
            self._drain(pipe, bg, live=True)
            out = pipe.step()
            if out is None:
                continue
            send(out)
            st["fps"] = fps.tick()
            self.frame.emit(self._preview(out, pipe))

            if now - last_status > 0.1:
                last_status = now
                st["users"] = users
                st["warped"], st["animating"] = warp.warped, warp.animating
                st["capturing"] = bg.capturing
                st["countdown"] = (bg.countdown_until - now) if bg.countdown_until else None
                st["gesture"] = (min((now - pipe.gesture_since) / wc.GESTURE_HOLD_SEC, 1.0)
                                 if pipe.gesture_since else None)
                if wc.BG_FILE.exists():
                    m = wc.BG_FILE.stat().st_mtime
                    if m != last_bg_mtime:
                        last_bg_mtime = m
                    st["bg_time"] = m
                self.status.emit(dict(st))

        pipe.close()
        if vcam is not None:
            vcam.close()

    def _after_first_frame(self) -> None:
        msg = self.backend.after_first_frame()   # Linux: ให้ PipeWire เห็น Warp Cam (Zen/Discord)
        if msg:
            self.message.emit(msg)

    def _drain(self, pipe: wc.Pipeline, bg: wc.Background, live: bool, reason: str = "") -> None:
        while True:
            try:
                cmd, arg = self.cmds.get_nowait()
            except queue.Empty:
                return
            if cmd == "gestures":
                pipe.gestures_enabled = arg
            elif not live and cmd == "bg" and reason == "idle":
                self.pending_bg = True   # เปิดกล้องจริงชั่วคราวเพื่อถ่ายพื้นหลัง แล้วกลับไปรอเอง
                self.message.emit("กำลังเปิดกล้องเพื่อถ่ายพื้นหลัง...")
            elif not live and cmd == "warp" and reason == "idle":
                self.message.emit(f"ยังไม่มีโปรแกรมประชุมเปิด {self.backend.vcam_name} — "
                                  f"เลือกกล้อง {self.backend.vcam_name} ใน Meet/Discord ก่อน")
            elif not live:
                self.message.emit("กล้องจริงยังไม่พร้อม")
            elif cmd == "bg":
                bg.request_capture()
            elif cmd == "warp":
                pipe.do_warp()

    def _preview(self, out: np.ndarray, pipe: wc.Pipeline | None) -> QImage:
        H, W = out.shape[:2]
        h = round(H * PREVIEW_W / W)
        img = cv2.resize(out, (PREVIEW_W, h), interpolation=cv2.INTER_AREA)
        if pipe is None:   # ภาพรอ: ไม่กลับซ้ายขวา ไม่งั้นตัวหนังสือกลับด้าน
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
        if self.debug and pipe.gest is not None:
            g, s = pipe.gest.state, PREVIEW_W / pipe.work[0]
            if g.box:
                x0, y0, x1, y1 = (int(v * s) for v in g.box)
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 2)
            for x, y in g.tips:
                cv2.circle(img, (int(x * PREVIEW_W), int(y * h)), 5, (0, 255, 0), -1)
        if self.mirror:
            img = cv2.flip(img, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()


# ---------------------------------------------------------------- UI
class Preview(QLabel):
    """ภาพพรีวิวแบบรักษาสัดส่วน + ตัวเลขนับถอยหลัง + แถบค้างท่า ซ้อนด้านบน"""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("preview")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 180)
        self.setText("กำลังเปิดกล้อง...")
        self._img: QImage | None = None
        self.countdown = QLabel(self)
        self.countdown.setObjectName("countdown")
        self.countdown.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.countdown.hide()
        self.hold = QProgressBar(self)
        self.hold.setRange(0, 100)
        self.hold.setTextVisible(False)
        self.hold.hide()

    def set_image(self, img: QImage) -> None:
        self._img = img
        self._render()

    def resizeEvent(self, e) -> None:  # noqa: N802
        self.countdown.setGeometry(0, 0, self.width(), self.height())
        self.hold.setGeometry(24, self.height() - 22, self.width() - 48, 6)
        self._render()
        super().resizeEvent(e)

    def _render(self) -> None:
        if self._img is not None:
            self.setPixmap(QPixmap.fromImage(self._img).scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))


class Window(QMainWindow):
    def __init__(self, backend: Backend, camera=0) -> None:
        super().__init__()
        self.backend = backend
        name = backend.vcam_name
        self.setWindowTitle("Warp Cam")
        if ICON.exists():
            self.setWindowIcon(QIcon(str(ICON)))
        self.resize(1320, 680)

        self.preview = Preview()

        # ---- sidebar
        side = QFrame()
        side.setObjectName("side")
        side.setFixedWidth(290)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(18, 18, 18, 18)
        sl.setSpacing(10)

        title = QLabel("Warp Cam")
        title.setObjectName("title")
        self.pill = QLabel()
        self.pill.setObjectName("pill")
        head = QHBoxLayout()
        head.addWidget(title)
        head.addStretch()
        head.addWidget(self.pill)
        sl.addLayout(head)
        self.fps = QLabel("")
        self.fps.setObjectName("muted")
        sl.addWidget(self.fps)

        self.banner = QLabel()
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        self.banner.hide()
        sl.addWidget(self.banner)

        sl.addSpacing(6)
        self.btn_warp = QPushButton("วาร์ปหายไป  (W)")
        self.btn_warp.setObjectName("primary")
        self.btn_warp.clicked.connect(lambda: self.worker.cmds.put(("warp", None)))
        sl.addWidget(self.btn_warp)
        self.btn_bg = QPushButton("ถ่ายพื้นหลังใหม่  (B)")
        self.btn_bg.clicked.connect(lambda: self.worker.cmds.put(("bg", None)))
        sl.addWidget(self.btn_bg)

        sl.addSpacing(8)
        lab = QLabel("พื้นหลัง")
        lab.setObjectName("section")
        sl.addWidget(lab)
        self.bg_thumb = QLabel()
        self.bg_thumb.setFixedHeight(158)
        self.bg_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bg_thumb.setStyleSheet("background:#0c0d10; border-radius:8px;")
        sl.addWidget(self.bg_thumb)
        self.bg_caption = QLabel("ยังไม่มีพื้นหลัง — กด ถ่ายพื้นหลังใหม่")
        self.bg_caption.setObjectName("muted")
        sl.addWidget(self.bg_caption)
        self._bg_shown = None

        sl.addSpacing(8)
        lab = QLabel("ตั้งค่า")
        lab.setObjectName("section")
        sl.addWidget(lab)
        self.cb_gesture = QCheckBox("ใช้ท่าแตะหน้าผากเพื่อวาร์ป")
        self.cb_gesture.setChecked(True)
        self.cb_gesture.toggled.connect(lambda v: self.worker.cmds.put(("gestures", v)))
        self.cb_mirror = QCheckBox("กลับซ้าย-ขวาในพรีวิว")
        self.cb_mirror.setChecked(True)
        self.cb_mirror.toggled.connect(lambda v: setattr(self.worker, "mirror", v))
        self.cb_debug = QCheckBox("แสดงจุดตรวจจับ (debug)")
        self.cb_debug.toggled.connect(lambda v: setattr(self.worker, "debug", v))
        for cb in (self.cb_gesture, self.cb_mirror, self.cb_debug):
            sl.addWidget(cb)

        sl.addSpacing(8)
        lab = QLabel(f"โปรแกรมที่เปิด {name} อยู่")
        lab.setObjectName("section")
        sl.addWidget(lab)
        self.users = QLabel("—")
        self.users.setWordWrap(True)
        sl.addWidget(self.users)

        sl.addStretch()
        self.toast = QLabel()
        self.toast.setObjectName("toast")
        self.toast.setWordWrap(True)
        self.toast.hide()
        sl.addWidget(self.toast)
        hint = QLabel(f"เปิด webcam ค้างไว้ แล้วเลือกกล้อง “{name}” ในโปรแกรมประชุม (Meet / Discord / Zoom ฯลฯ)")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        sl.addWidget(hint)

        # ---- layout
        root = QWidget()
        root.setObjectName("root")
        rl = QHBoxLayout(root)
        rl.setContentsMargins(16, 16, 0, 16)
        rl.setSpacing(16)
        rl.addWidget(self.preview, 1)
        rl.addWidget(side)
        self.setCentralWidget(root)

        for key, fn in (("W", lambda: self.worker.cmds.put(("warp", None))),
                        ("B", lambda: self.worker.cmds.put(("bg", None))),
                        ("D", self.cb_debug.toggle), ("M", self.cb_mirror.toggle)):
            QShortcut(QKeySequence(key), self, activated=fn)

        self._toast_timer = QTimer(self, singleShot=True, timeout=self.toast.hide)

        # ---- worker thread
        self.thread = QThread()
        self.worker = Worker(backend, camera)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.frame.connect(self.preview.set_image)
        self.worker.status.connect(self.on_status)
        self.worker.message.connect(self.show_toast)
        self.thread.start()

    # ---- slots
    def show_toast(self, text: str) -> None:
        self.toast.setText(text)
        self.toast.show()
        self._toast_timer.start(4000)

    def set_pill(self, text: str, fg: str, bgc: str) -> None:
        self.pill.setText(text)
        self.pill.setStyleSheet(f"color:{fg}; background:{bgc};")

    def on_status(self, st: dict) -> None:
        phase = st["phase"]
        if phase == "loading":
            self.set_pill("กำลังโหลด", "#ffd28a", "#3a2a12")
        elif phase == "error":
            self.set_pill("กล้องไม่ว่าง", "#ffb3b3", "#3d1a1d")
        elif phase == "idle":
            self.set_pill("พร้อม · รอ", "#b9dcff", "#16283a")
        elif st["vcam"] is True:
            self.set_pill("● LIVE", "#9df2b4", "#173323")
        else:
            self.set_pill("พรีวิวเท่านั้น", "#ffd28a", "#3a2a12")

        banner = ""
        if isinstance(st["vcam"], str):
            banner = st["vcam"]
        if st["cam_error"]:
            banner = st["cam_error"] + "\nปิดโปรแกรมที่ใช้กล้องจริงอยู่ แล้ว webcam จะลองใหม่เอง"
        elif phase == "idle":
            banner = (f"ยังไม่มีโปรแกรมประชุมเปิด {self.backend.vcam_name} จึงปิดกล้องจริงไว้ "
                      f"เลือกกล้อง “{self.backend.vcam_name}” ใน Meet / Discord แล้วกล้องจะเปิดเอง")
        self.banner.setText(banner)
        self.banner.setVisible(bool(banner))

        self.fps.setText(f"{st['fps']:.0f} fps" if phase == "live" else "")
        live = phase == "live"
        has_bg = st["bg_time"] is not None
        self.btn_warp.setEnabled(live and has_bg and not st["capturing"] and not st["animating"])
        self.btn_warp.setText("วาร์ปกลับมา  (W)" if st["warped"] else "วาร์ปหายไป  (W)")
        self.btn_bg.setEnabled((live or phase == "idle") and not st["capturing"])

        cd = st["countdown"]
        if cd is not None and cd > 0:
            self.preview.countdown.setText(str(int(cd) + 1))
            self.preview.countdown.show()
        elif st["capturing"]:
            self.preview.countdown.setText("📸")
            self.preview.countdown.show()
        else:
            self.preview.countdown.hide()
        g = st["gesture"]
        self.preview.hold.setVisible(g is not None)
        if g is not None:
            self.preview.hold.setValue(int(g * 100))

        if st["users"] is None:
            self.users.setText(f"(ตรวจไม่ได้บน {self.backend.os_name})")
        else:
            self.users.setText("\n".join(st["users"]) if st["users"] else "ยังไม่มี")

        if has_bg and st["bg_time"] != self._bg_shown:
            self._bg_shown = st["bg_time"]
            pm = QPixmap(str(wc.BG_FILE))
            if not pm.isNull():
                self.bg_thumb.setPixmap(pm.scaled(self.bg_thumb.width() or 250, 158,
                                                  Qt.AspectRatioMode.KeepAspectRatio,
                                                  Qt.TransformationMode.SmoothTransformation))
                when = datetime.fromtimestamp(st["bg_time"]).strftime("%d/%m %H:%M")
                self.bg_caption.setText(f"บันทึกเมื่อ {when}")

    def closeEvent(self, e) -> None:  # noqa: N802
        self.worker.running = False
        self.thread.quit()
        self.thread.wait(3000)
        super().closeEvent(e)


def single_instance() -> QLockFile | None:
    """กันเปิดซ้อน 2 หน้าต่าง (กล้องจริง/กล้องเสมือนใช้ได้ทีละตัว) ใช้ได้ทุก OS"""
    wc.DATA_DIR.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(wc.DATA_DIR / "app.lock"))
    lock.setStaleLockTime(0)   # ไม่ถือว่า lock เก่าตามเวลา (ถ้า process เจ้าของตายไปแล้ว Qt ปลดให้เอง)
    if lock.tryLock(0):
        return lock
    ok, *_ = lock.getLockInfo()
    if not ok:   # ไฟล์ lock ว่าง/อ่านไม่ออก (เช่น ไฟล์จากเวอร์ชันเก่าที่ใช้ fcntl) -> ไม่มีเจ้าของจริง
        lock.removeStaleLockFile()
        if lock.tryLock(0):
            return lock
    return None


def main(backend: Backend) -> None:
    """เรียกจาก linux/run.py, windows/run.py, mac/run.py"""
    ap = argparse.ArgumentParser(description=f"Warp Cam webcam ({backend.os_name})")
    ap.add_argument("--camera", default="0", help="เลข index ของกล้องจริง (default 0) ถ้าเปิดผิดตัวให้ลอง 1, 2")
    args, qt_args = ap.parse_known_args()
    QApplication.setDesktopFileName(APP_ID)   # Wayland app_id ให้ตรงกับไฟล์ .desktop
    app = QApplication(sys.argv[:1] + qt_args)
    app.setApplicationName("Warp Cam")
    app.setStyleSheet(STYLE)
    app.setFont(QFont("Noto Sans Thai", 10))
    lock = single_instance()
    if lock is None:
        w = QLabel("Warp Cam เปิดอยู่แล้วในอีกหน้าต่าง")
        w.setMargin(30)
        w.show()
        sys.exit(app.exec())
    win = Window(backend, wc.camera_src(args.camera))
    win.show()
    sys.exit(app.exec())

