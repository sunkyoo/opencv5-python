import sys
import numpy as np
import cv2

cap = cv2.VideoCapture("pets2000.mp4")

if not cap.isOpened():
    print("Video open failed!")
    sys.exit()

ret, back = cap.read()

if not ret:
    print("Background image registration failed!")
    sys.exit()

back = cv2.cvtColor(back, cv2.COLOR_BGR2GRAY)
back = cv2.GaussianBlur(back, None, 2.0)
back_f = back.astype(np.float32)

pos = 1
while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, None, 2.0)

    cv2.accumulateWeighted(gray, back_f, 0.005)
    back = back_f.astype(np.uint8)

    diff = cv2.absdiff(gray, back)
    _, bin = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
    bin = cv2.morphologyEx(bin, cv2.MORPH_CLOSE, None)

    cnt, _, stats, _ = cv2.connectedComponentsWithStats(bin)

    for i in range(1, cnt):
        x, y, w, h, s = stats[i]

        if s > 500:
            cv2.rectangle(frame, (x, y, w, h), (0, 0, 255), 2)

    cv2.putText(frame, f"Frame: {pos}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
    pos += 1

    cv2.imshow("frame", frame)
    cv2.imshow("back", back)
    cv2.imshow("bin", bin)

    if cv2.waitKey(20) == 27:
        break

cap.release()
cv2.destroyAllWindows()
