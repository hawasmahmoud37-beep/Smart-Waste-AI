from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(
    BASE_DIR / "smart_waste_model_improved.tflite"
    if (BASE_DIR / "smart_waste_model_improved.tflite").exists()
    else BASE_DIR.parent / "model" / "smart_waste_model_improved.tflite"
)
LABELS_PATH = str(
    BASE_DIR / "labels.txt"
    if (BASE_DIR / "labels.txt").exists()
    else BASE_DIR.parent / "model" / "labels.txt"
)

with open(LABELS_PATH, "r", encoding="utf-8") as file:
    labels = [line.strip() for line in file if line.strip()]

interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

height = int(input_details[0]["shape"][1])
width = int(input_details[0]["shape"][2])

print("Smart Waste AI is ready!")
print("Classes:", labels)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not detected!")
    raise SystemExit

print("Camera started. Press Q to exit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Camera capture failed!")
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (width, height))
    image = image.astype(np.float32)
    image = np.expand_dims(image, axis=0)

    interpreter.set_tensor(input_details[0]["index"], image)
    interpreter.invoke()

    predictions = interpreter.get_tensor(output_details[0]["index"])[0]
    index = int(np.argmax(predictions))
    confidence = float(predictions[index]) * 100

    result = f"{labels[index].upper()} - {confidence:.1f}%"

    cv2.rectangle(frame, (10, 10), (frame.shape[1] - 10, 65), (0, 0, 0), -1)
    cv2.putText(
        frame,
        result,
        (20, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
    )

    cv2.imshow("Smart Waste AI", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Smart Waste AI stopped.")
