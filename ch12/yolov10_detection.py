import sys
import numpy as np
import cv2

# Model file: https://github.com/THU-MIG/yolov10/releases/tag/v1.1
# Classname file: https://github.com/opencv/opencv/tree/5.0.0/samples/data/dnn

model_file = "YOLOv10/yolov10n.onnx"
class_file = "YOLOv10/object_detection_classes_yolo.txt"
scale_factor = 1/255.
blob_width, blob_height = 640, 640
confThreshold = 0.4

try:
    net = cv2.dnn.readNet(model_file)
except cv2.error:
    print("Model file load failed!")
    sys.exit()

try:
    with open(class_file, "rt") as f:
        classNames = f.read().strip().splitlines()
except FileNotFoundError:
    print("Class name file load failed!")
    sys.exit()

def drawPrediction(img, classId, conf, box):
    h, w = img.shape[:2]

    x1, y1, x2, y2 = box
    x1 = int(x1 * w / blob_width)
    y1 = int(y1 * h / blob_height)
    x2 = int(x2 * w / blob_width)
    y2 = int(y2 * h / blob_height)

    text = f"{classNames[classId]}: {conf:.2f}"
    textSize, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    y1 = max(y1, textSize[1])

    cv2.rectangle(img, (x1, y1), (x2, y2), colors[classId], 2)
    cv2.rectangle(img, (x1 - 1, y1 - textSize[1] - 2), (x1 + textSize[0], y1),
                  colors[classId], -1)
    cv2.putText(img, text, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 1, cv2.LINE_AA)

colors = np.random.uniform(0, 255, size=(len(classNames), 3))

filenames = ["dog.jpg", "horses.jpg", "person.jpg", "broadway.jpg"]

for filename in filenames:
    img = cv2.imread(filename)

    if img is None:
        print("Image load failed!", filename)
        continue

    blob = cv2.dnn.blobFromImage(img, scalefactor=scale_factor,
                                 size=(blob_width, blob_height),
                                 swapRB=True)
    net.setInput(blob)
    outs = net.forward()   # outs.shape=(1, 300, 6), outs.dtype=float32
    preds = outs[0, :, :]  # (1, 300, 6) -> (300, 6)

    for i in range(preds.shape[0]):
        box = preds[i, :4]
        conf = float(preds[i, 4])
        class_id = int(preds[i, 5])

        if conf > confThreshold:
            drawPrediction(img, class_id, conf, box)

    t, _ = net.getPerfProfile()
    inf_time = t * 1000.0 / cv2.getTickFrequency()
    text = f"Inf time: {inf_time:6.2f} ms"
    cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))

    cv2.imshow("img", img)
    cv2.waitKey()

cv2.destroyAllWindows()
