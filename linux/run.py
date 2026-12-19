"""เปิด webcam บน Linux:  .venv/bin/python linux/run.py

กล้องเสมือน "Warp Cam" (/dev/video10) ต้องติดตั้งก่อนครั้งเดียวด้วย ./linux/setup_vcam.sh
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # ให้ import core/, effects/ ได้

from core.gui import main  # noqa: E402
from linux.backend import LinuxBackend  # noqa: E402

if __name__ == "__main__":
    main(LinuxBackend())
