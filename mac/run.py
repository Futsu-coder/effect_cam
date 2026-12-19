"""เปิด webcam บน macOS:  .venv/bin/python mac/run.py

ต้องมี OBS Studio และกด Start Virtual Camera ใน OBS หนึ่งครั้งก่อน
ในโปรแกรมประชุมให้เลือกกล้อง "OBS Virtual Camera"
ครั้งแรก macOS จะถามสิทธิ์กล้องให้ Terminal ให้กดอนุญาต
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # ให้ import core/, effects/ ได้

from core.gui import main  # noqa: E402
from mac.backend import MacBackend  # noqa: E402

if __name__ == "__main__":
    main(MacBackend())
