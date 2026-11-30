import sys
import cv2

# Model & Config file: 
# https://github.com/opencv/opencv/tree/5.0.0/samples/dnn/face_detector

model = "ssd_face_detector/opencv_face_detector_uint8.pb"
config = "ssd_face_detector/opencv_face_detector.pbtxt"

try:
    net = cv2.dnn.readNet(model, config)
except cv2.error:
    print("Model file load failed!")
    sys.exit()

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera open failed!")
    sys.exit()

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame read failed!")
        break

    blob = cv2.dnn.blobFromImage(frame, scalefactor=1,
                                 size=(300, 300), 
                                 mean=(104, 117, 123))
    net.setInput(blob)
    out = net.forward()       # out.shape=(1, 1, 200, 7)
    detect = out[0, 0, :, :]  # detect.shape=(200, 7)

    for i in range(detect.shape[0]):
        confidence = detect[i, 2]
        if confidence >= 0.5:
            x1 = int(detect[i, 3] * w)
            y1 = int(detect[i, 4] * h)
            x2 = int(detect[i, 5] * w)
            y2 = int(detect[i, 6] * h)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0))

            text = f"Face: {int(confidence*100)}%"
            cv2.putText(frame, text, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0))

    t, _ = net.getPerfProfile()
    inf_time = t * 1000.0 / cv2.getTickFrequency()
    text = f"Inf time: {inf_time:6.2f} ms"
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))

    cv2.imshow("frame", frame)

    if cv2.pollKey() == 27:
        break

cv2.destroyAllWindows()
