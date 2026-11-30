import sys
import cv2

cap = cv2.VideoCapture("video1.mp4")

if not cap.isOpened():
    print("Video open failed!")
    sys.exit()

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)

print(f"Frame Size: {w}x{h}")
print(f"Frame count: {cnt}")
print(f"FPS: {fps:5.2f}")

delay = round(1000 / fps) if fps > 0 else 30
pos = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    text = f"Frame: {pos} / {cnt}"
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
    pos += 1

    cv2.imshow("frame", frame)
    if cv2.waitKey(delay) == 27:
        break

cap.release()
cv2.destroyAllWindows()
