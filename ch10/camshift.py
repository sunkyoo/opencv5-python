import sys
import cv2

cap = cv2.VideoCapture("dolphin.mp4")

if not cap.isOpened():
    print("Video open failed!")
    sys.exit()

_, frame = cap.read()
rc = cv2.selectROI(frame)

if rc[2] == 0 or rc[3] == 0:
    print("ROI select failed!")
    sys.exit()

x, y, w, h = rc
roi = frame[y:y+h, x:x+w]
roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

channels = [0, 1]
histSize = [90, 128]
ranges = [0, 180, 0, 256]
hist = cv2.calcHist([roi_hsv], channels, None, histSize, ranges)
hist = cv2.normalize(cv2.log(hist+1), None, 0, 255, cv2.NORM_MINMAX)

term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)

pos = 1
while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    backproj = cv2.calcBackProject([frame_hsv], channels, hist, ranges, 1)

    rbox, rc = cv2.CamShift(backproj, rc, term_crit)

    cv2.rectangle(frame, rc, (0, 255, 0), 2)
    cv2.ellipse(frame, rbox, (255, 255, 0), 2, lineType=cv2.LINE_AA)
    cv2.putText(frame, f"Frame: {pos}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
    pos += 1

    cv2.imshow("frame", frame)
    if cv2.waitKey(10) == 27:
        break

cap.release()
cv2.destroyAllWindows()
