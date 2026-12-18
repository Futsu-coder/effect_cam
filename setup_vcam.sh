#!/usr/bin/env bash
# ติดตั้งและตั้งค่ากล้องเสมือน "Warp Cam" (/dev/video10) ด้วย v4l2loopback
# รัน: ./setup_vcam.sh   (จะถามรหัส sudo)
set -euo pipefail

DEVICE_NR=10
LABEL="Warp Cam"

echo "==> ติดตั้ง v4l2loopback (dkms จะ build โมดูลให้ kernel $(uname -r))"
sudo pacman -S --needed --noconfirm v4l2loopback-dkms v4l2loopback-utils

echo "==> ตั้งให้โหลดอัตโนมัติทุกครั้งที่บูต"
echo "v4l2loopback" | sudo tee /etc/modules-load.d/v4l2loopback.conf >/dev/null
# exclusive_caps=1 จำเป็นเพื่อให้ Chrome / Google Meet / Zoom มองเห็นเป็นกล้อง
echo "options v4l2loopback devices=1 video_nr=${DEVICE_NR} card_label=\"${LABEL}\" exclusive_caps=1" \
  | sudo tee /etc/modprobe.d/v4l2loopback.conf >/dev/null

echo "==> โหลดโมดูลตอนนี้เลย"
sudo modprobe -r v4l2loopback 2>/dev/null || true
sudo modprobe v4l2loopback

if [[ -e /dev/video${DEVICE_NR} ]]; then
  echo "เสร็จแล้ว: /dev/video${DEVICE_NR} ($(cat /sys/class/video4linux/video${DEVICE_NR}/name))"
  echo "รันต่อด้วย: .venv/bin/python warp_cam.py --vcam"
else
  echo "ไม่พบ /dev/video${DEVICE_NR} — ดู: sudo dmesg | tail" >&2
  exit 1
fi
