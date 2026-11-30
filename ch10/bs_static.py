import sys
import cv2

cap = cv2.VideoCapture("pets2000.mp4")

if not cap.isOpened():
    print("Video open failed!")
    sys.exit()

ret, back = cap.read()

if not ret:
    print("Background image registration failed!")
    sys.exit()

cv2.imshow("back", back)

back = cv2.cvtColor(back, cv2.COLOR_BGR2GRAY)

pos = 1
while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray, back)
    _, bin = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

    cv2.putText(frame, f"Frame: {pos}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
    pos += 1

    cv2.imshow("frame", frame)
    cv2.imshow("diff", diff)
    cv2.imshow("bin", bin)

    if cv2.waitKey(20) == 27:
        break

cap.release()
cv2.destroyAllWindows()
