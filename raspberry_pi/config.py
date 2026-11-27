"""Configuration for Smart Waste AI on Raspberry Pi 3."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "model"
MODEL_PATH = str(
    BASE_DIR / "smart_waste_model_improved.tflite"
    if (BASE_DIR / "smart_waste_model_improved.tflite").exists()
    else MODEL_DIR / "smart_waste_model_improved.tflite"
)
LABELS_PATH = str(
    BASE_DIR / "labels.txt"
    if (BASE_DIR / "labels.txt").exists()
    else MODEL_DIR / "labels.txt"
)

# Camera settings (V4L2 avoids slow GStreamer probing on Raspberry Pi)
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Smart classification & sorting logic
VOTING_WINDOW = 5
MIN_VOTES_REQUIRED = 4
DEFAULT_CONFIDENCE_THRESHOLD = 75.0  # Percent (0..100)
MIN_CONFIDENCE_STEP = 5.0
DUPLICATE_COOLDOWN_SEC = 4.0

# Motor hardware settings (keep False until Phase 5 wiring + stable 5V PSU)
MOTOR_ENABLED = False
MOTOR_GPIO_PINS = (17, 18, 27, 22)  # ULN2003 IN1, IN2, IN3, IN4 (BCM)
MOTOR_STEP_DELAY_SEC = 0.002
MOTOR_HOLD_AT_BIN_SEC = 1.2

# 28BYJ-48 half-step mode has 4096 steps per full 360-degree revolution
STEPS_PER_REVOLUTION = 4096
BIN_STEPS = {
    "cardboard": 0,
    "glass": 682,
    "metal": 1365,
    "paper": 2048,
    "plastic": 2730,
    "trash": 3413,
}

# Future Bin Full sensors hook
BIN_FULL_SENSORS_ENABLED = False

# Display labels & theme accents
CLASS_META = {
    "cardboard": {"ar": "كرتون", "color": "#D97706"},
    "glass": {"ar": "زجاج", "color": "#0EA5E9"},
    "metal": {"ar": "معدن", "color": "#64748B"},
    "paper": {"ar": "ورق", "color": "#10B981"},
    "plastic": {"ar": "بلاستيك", "color": "#3B82F6"},
    "trash": {"ar": "نفايات أخرى", "color": "#EF4444"},
}
