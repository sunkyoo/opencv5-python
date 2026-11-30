import sys
import cv2

cap = cv2.VideoCapture("vtest.avi")

if not cap.isOpened():
    print("Video open failed!")
    sys.exit()

fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps)

bs = cv2.createBackgroundSubtractorMOG2()

pos = 0
while True:
    ret, frame = cap.read()

    if not ret:
        break

    fgmask = bs.apply(frame)
    back = bs.getBackgroundImage()

    cnt, _, stats, _ = cv2.connectedComponentsWithStats(fgmask)

    for i in range(1, cnt):
        x, y, w, h, s = stats[i]

        if s > 400:
            cv2.rectangle(frame, (x, y, w, h), (0, 0, 255), 2)

    cv2.putText(frame, f"Frame: {pos}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
    pos += 1

    cv2.imshow("frame", frame)
    cv2.imshow("back", back)
    cv2.imshow("fgmask", fgmask)

    if cv2.waitKey(delay) == 27:
        break

cap.release()
cv2.destroyAllWindows()
