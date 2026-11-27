#!/usr/bin/env bash
set -e
cd /home/mahmoudhawas/Smart_waste_AI
pkill -f "venv/bin/python.*smart_waste_camera.py" 2>/dev/null || true
pkill -f "venv/bin/python.*smart_waste_dashboard.py" 2>/dev/null || true
sleep 0.4
v4l2-ctl -d /dev/video0 -c sharpness=4,contrast=135,saturation=75,gamma=4,backlight_compensation=2 2>/dev/null || true
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/mahmoudhawas/.Xauthority}"
exec /home/mahmoudhawas/Smart_waste_AI/venv/bin/python /home/mahmoudhawas/Smart_waste_AI/smart_waste_dashboard.py
