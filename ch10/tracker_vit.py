import sys
import cv2

cap = cv2.VideoCapture("car_drive.mp4")

if not cap.isOpened():
    print("Video open failed!")
    sys.exit()

_, frame = cap.read()
rc = cv2.selectROI(frame)

if rc[2] == 0 or rc[3] == 0:
    print("ROI select failed!")
    sys.exit()

params = cv2.TrackerVit.Params()
params.net = "object_tracking_vittrack_2023sep.onnx"
tracker = cv2.TrackerVit.create(params)
tracker.init(frame, rc)

pos = 1
while True:
    ret, frame = cap.read()

    if not ret:
        break

    ret, rc = tracker.update(frame)

    if not ret:
        print("Target not found!")
        break

    cv2.rectangle(frame, rc, (0, 0, 255), 2)
    cv2.putText(frame, f"Frame: {pos}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
    pos += 1

    cv2.imshow("frame", frame)
    if cv2.waitKey(10) == 27:
        break

cap.release()
cv2.destroyAllWindows()
