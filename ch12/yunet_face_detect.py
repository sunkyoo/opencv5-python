import sys
import numpy as np
import cv2

# Model file: 
# https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

model = "YuNet/face_detection_yunet_2026may.onnx"

try:
    fd = cv2.FaceDetectorYN.create(model, None, None, 0.8)
except cv2.error:
    print("Model file load failed!")
    sys.exit()

landmark_colors = [(255,   0,   0),  # right eye
                   (  0,   0, 255),  # left eye
                   (  0, 255,   0),  # nose tip
                   (255,   0, 255),  # right mouth corner
                   (  0, 255, 255)]  # left mouth corner

filenames = ["audrey1.jpg", "audrey2.jpg", "audrey3.jpg"]

for filename in filenames:
    img = cv2.imread(filename)

    if img is None:
        print("Image load failed:", filename)
        continue

    tm = cv2.TickMeter()
    tm.start()

    h, w = img.shape[:2]
    fd.setInputSize((w, h))
    _, faces = fd.detect(img)

    tm.stop()
    print(f"{filename} ({w} x {h}): {tm.getTimeMilli():5.2f} ms")

    if faces is not None:
        for face in faces:
            x, y, w, h = map(int, face[:4])
            cv2.rectangle(img, (x, y, w, h), (0, 255, 0), 2)

            landmarks = face[4:14].astype(np.int32).reshape((5, 2))
            for i, landmark in enumerate(landmarks):
                cv2.circle(img, landmark, 2, landmark_colors[i], 2, cv2.LINE_AA)

            text = f"{int(face[14]*100)}%"
            cv2.putText(img, text, (x, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.6, (0, 255, 0))

    cv2.imshow("img", img)
    cv2.waitKey()

cv2.destroyAllWindows()
