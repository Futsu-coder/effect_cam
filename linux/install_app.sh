#!/usr/bin/env bash
# เพิ่ม "Warp Cam" ในเมนูแอป (Super+Space ใน Omarchy)
#   ./linux/install_app.sh            ติดตั้ง
#   ./linux/install_app.sh uninstall  เอาออก
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # โฟลเดอร์โปรเจกต์ (สคริปต์นี้อยู่ใน linux/)
DESKTOP="$HOME/.local/share/applications/warp-cam.desktop"

if [[ "${1:-}" == "uninstall" ]]; then
  rm -f "$DESKTOP"
  echo "เอา Warp Cam ออกจากเมนูแล้ว"
  exit 0
fi

mkdir -p "$(dirname "$DESKTOP")"
cat > "$DESKTOP" <<EOF
[Desktop Entry]
Type=Application
Name=Warp Cam
Comment=Virtual camera with Dragon Ball style warp effect
Exec="$DIR/.venv/bin/python" "$DIR/linux/run.py"
Path=$DIR
Icon=$DIR/assets/icon.png
Terminal=false
Categories=AudioVideo;Video;
StartupWMClass=warp-cam
EOF
update-desktop-database "$(dirname "$DESKTOP")" 2>/dev/null || true
echo "ติดตั้งแล้ว: เปิดจากเมนูแอปโดยพิมพ์ \"Warp Cam\""
