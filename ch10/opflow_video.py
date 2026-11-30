import sys
import cv2

colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
          (0, 255, 255), (255, 0, 255), (128, 255, 0), (0, 128, 128)]

cap = cv2.VideoCapture("modern_house.mp4")

if not cap.isOpened():
    print("Video open failed!")
    sys.exit()

_, frame = cap.read()
gray1 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

pts1 = cv2.goodFeaturesToTrack(gray1, 100, 0.01, 10)
pts2 = None

pos = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray2 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if pts1 is not None:
        pts2, status, _ = cv2.calcOpticalFlowPyrLK(gray1, gray2, pts1, None)

        for i in range(pts2.shape[0]):
            if status[i, 0] == 1:
                pt = tuple(pts2[i, 0].astype(int))
                cv2.circle(frame, pt, 4, colors[i % 8], 2, cv2.LINE_AA)

    cv2.putText(frame, f"Frame: {pos}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
    pos += 1

    cv2.imshow("frame", frame)
    if cv2.waitKey(20) == 27:
        break

    pts1 = pts2
    gray1 = gray2

cap.release()
cv2.destroyAllWindows()
