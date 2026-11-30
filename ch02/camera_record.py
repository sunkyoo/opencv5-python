import sys
import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera open failed!")
    sys.exit()

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fps = fps if fps > 0 else 30.0

print(f"Frame Size: {w}x{h}")
print(f"Camera FPS: {fps:5.2f}")

fourcc = cv2.VideoWriter_fourcc(*"XVID")
out = cv2.VideoWriter("output.avi", fourcc, fps, (w*2, h))

if not out.isOpened():
    print("VideoWriter open failed!")
    cap.release()
    sys.exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    inversed = ~frame
    dst = cv2.hconcat([frame, inversed])

    out.write(dst)

    cv2.imshow("dst", dst)

    if cv2.pollKey() == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()
