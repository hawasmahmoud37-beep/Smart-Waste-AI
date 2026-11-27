# Smart Waste AI

**Smart Waste AI** is an autonomous, edge-AI waste classification and sorting system built for **Raspberry Pi 3** with a **1024x600 touchscreen dashboard**, **USB/CSI camera**, **LiteRT (TFLite)** deep learning inference, and a **28BYJ-48 + ULN2003** stepper motor sorting mechanism.

---

## System Architecture

```mermaid
flowchart LR
    CAM["Camera (640x480 RGB)"] --> PRE["Resize 128x128 (float32 0..255)"]
    PRE --> AI["MobileNetV2 TFLite (LiteRT + XNNPACK)"]
    AI --> VOTE["Multi-frame Voting & Confidence Threshold"]
    VOTE --> DUP["Duplicate Prevention Cooldown"]
    DUP --> UI["1024x600 PyQt5 Touchscreen Dashboard"]
    DUP --> MOT["28BYJ-48 Stepper + ULN2003 Driver"]
    MOT --> HOME["Auto Homing -> Ready"]
```

---

## AI Model Technical Breakdown (`model/smart_waste_model_improved.tflite`)

| Property | Verified Specification |
|---|---|
| **Base Architecture** | `MobileNetV2` (`mobilenetv2_1.00_128`) |
| **Format & Size** | TensorFlow Lite / LiteRT (`float32`), `8,916,644` bytes (~8.9 MB) |
| **Input Tensor** | `serving_default_input_layer_1:0` — Shape `[1, 128, 128, 3]`, `float32` |
| **Internal Preprocessing** | Built-in Rescaling (`MUL` + `ADD` ops at graph entry) — **feed raw `0..255` float32 RGB** (no external normalization) |
| **Output Tensor** | `StatefulPartitionedCall_1:0` — Shape `[1, 6]`, `float32` (Softmax probabilities) |
| **Graph Structure** | `177` tensors (`109` constant weight tensors), `2,214,506` parameters |
| **Operators (`68` ops)** | `35` `CONV_2D`, `17` `DEPTHWISE_CONV_2D`, `11` `ADD`, `1` `MUL`, `1` `MEAN` (`GlobalAveragePooling2D`), `1` `FULLY_CONNECTED` (`Dense 1280->6`), `1` `SOFTMAX` |
| **Classes (`labels.txt`)** | `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash` |
| **Dataset & Validation** | `2,527` total images (`2,022` train / `505` validation) — **84.16%** validation accuracy |
| **Raspberry Pi 3 Speed** | **~100–115 ms** per inference (~9–10 FPS) via `ai-edge-litert` + `XNNPACK` |

---

## Repository Structure

```text
Smart_Waste_AI/
├── model/
│   ├── smart_waste_model_improved.tflite   # Trained MobileNetV2 LiteRT model (8.9 MB)
│   └── labels.txt                          # 6 waste class labels in exact index order
├── raspberry_pi/
│   ├── smart_waste_dashboard.py            # 1024x600 PyQt5 touchscreen UI
│   ├── waste_classifier.py                 # LiteRT inference + multi-frame voting + duplicate guard
│   ├── motor_controller.py                 # 28BYJ-48 + ULN2003 controller (with safe sim mode)
│   ├── config.py                           # Central configuration (paths, thresholds, GPIO pins)
│   ├── run_dashboard.sh                    # One-click launcher for full touchscreen UI
│   └── run_camera.sh                       # One-click launcher for simple OpenCV preview
├── windows/
│   ├── smart_waste_camera.py               # Live webcam classifier for Windows testing
│   └── camera_test.py                      # Quick OpenCV webcam check
├── docs/
│   └── index.html                          # Interactive project showcase web page
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Raspberry Pi (Debian 13 Trixie / ARM64 / Python 3.13)

```bash
python3 -m venv --system-site-packages venv
./venv/bin/pip install ai-edge-litert
./venv/bin/python raspberry_pi/smart_waste_dashboard.py
```

### 2. Windows (Testing with Webcam)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install opencv-python numpy ai-edge-litert
python windows\smart_waste_camera.py
```

---

## Smart Features Implemented

- **Multi-frame Voting:** Requires consistent predictions across a sliding window (`5` frames, `4` agreeing by default) before triggering a sort.
- **Adjustable Confidence Threshold:** Live `+` / `-` touchscreen controls (`75%` default).
- **Duplicate Prevention:** Cooldown guard prevents sorting the same item twice.
- **Safe Motor Architecture & Homing:** `Sorting` -> `Returning` -> `Done` lifecycle with a safe simulation mode (`MOTOR_ENABLED = False`) until ULN2003 wiring and stable 5V power supply are verified.
- **Error Handling & Auto-Reconnect:** Recovers cleanly from USB camera disconnects and displays real-time Raspberry Pi under-voltage status (`vcgencmd get_throttled`).
