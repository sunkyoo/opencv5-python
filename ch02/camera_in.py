import sys
import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera open failed!")
    sys.exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Frame Size: {w}x{h}")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    inversed = ~frame

    cv2.imshow("frame", frame)
    cv2.imshow("inversed", inversed)

    if cv2.pollKey() == 27:
        break

cap.release()
cv2.destroyAllWindows()
