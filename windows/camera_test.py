
import cv2

# تشغيل كاميرا USB
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Camera not detected!")
else:
    print("SUCCESS: Camera is working!")

    while True:
        success, frame = camera.read()

        if not success:
            print("ERROR: Failed to capture image!")
            break

        cv2.imshow("Smart Waste AI - Camera Test", frame)

        # اضغط Q لإغلاق الكاميرا
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# إغلاق الكاميرا
camera.release()
cv2.destroyAllWindows()

print("Camera closed successfully.")
