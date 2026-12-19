#!/usr/bin/env bash
# ติดตั้ง Warp Cam เป็น systemd user service — เปิดเองทุกครั้งที่ login เหมือนกล้องจริง
#   ./linux/install_service.sh            ติดตั้ง + เริ่มทันที
#   ./linux/install_service.sh uninstall  เอาออก
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # โฟลเดอร์โปรเจกต์ (สคริปต์นี้อยู่ใน linux/)
UNIT="$HOME/.config/systemd/user/warp-cam.service"

if [[ "${1:-}" == "uninstall" ]]; then
  systemctl --user disable --now warp-cam.service 2>/dev/null || true
  rm -f "$UNIT"
  systemctl --user daemon-reload
  echo "เอา warp-cam service ออกแล้ว"
  exit 0
fi

[[ -e /dev/video10 ]] || { echo "ยังไม่มี /dev/video10 — รัน ./linux/setup_vcam.sh ก่อน" >&2; exit 1; }
[[ -x "$DIR/.venv/bin/python" ]] || { echo "ไม่พบ $DIR/.venv" >&2; exit 1; }

mkdir -p "$(dirname "$UNIT")"
cat > "$UNIT" <<EOF
[Unit]
Description=Warp Cam virtual camera (/dev/video10)
After=graphical-session.target pipewire.service
PartOf=graphical-session.target
# โปรเจกต์อยู่บนไดรฟ์ภายนอก ถ้ายังไม่ mount ให้ลองใหม่เรื่อย ๆ
StartLimitIntervalSec=0

[Service]
WorkingDirectory=$DIR
ExecStart="$DIR/.venv/bin/python" "$DIR/linux/service.py"
Environment=PYTHONUNBUFFERED=1
Restart=on-failure
RestartSec=5

[Install]
WantedBy=graphical-session.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now warp-cam.service
sleep 2
systemctl --user --no-pager --lines=0 status warp-cam.service | head -4

cat <<'EOF'

ติดตั้งเสร็จ — "Warp Cam" พร้อมใช้ในทุกแอปแล้ว (เปิดแอปที่เปิดค้างไว้ใหม่หนึ่งครั้ง)

คำสั่งควบคุม (ผูกเป็นคีย์ลัดใน Hyprland ได้):
  systemctl --user kill -s USR1 --kill-whom=main warp-cam   # ถ่ายพื้นหลังใหม่ (นับ 3 วิ แล้วเดินออกจากกล้อง)
  systemctl --user kill -s USR2 --kill-whom=main warp-cam   # วาร์ปออก/กลับ
  systemctl --user stop warp-cam                            # หยุด (เช่น ก่อนรันโหมดหน้าต่าง)
  journalctl --user -u warp-cam -f                          # ดู log
EOF
