r"""เปิด webcam บน Windows:  .venv\Scripts\python windows\run.py

ต้องมี OBS Studio และกด Start Virtual Camera ใน OBS หนึ่งครั้งก่อน
ในโปรแกรมประชุมให้เลือกกล้อง "OBS Virtual Camera"
"""

import os
import sys
from pathlib import Path

# ให้ Media Foundation เปิดกล้องเร็วขึ้น (ค่าเริ่มต้นบางเครื่องใช้เวลาเปิดกล้องหลายวินาที) ต้องตั้งก่อน import cv2
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # ให้ import core/, effects/ ได้

from core.gui import main  # noqa: E402
from windows.backend import WindowsBackend  # noqa: E402

if __name__ == "__main__":
    main(WindowsBackend())
