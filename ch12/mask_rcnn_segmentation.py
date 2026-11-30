import sys
import numpy as np
import cv2

# Model file: http://download.tensorflow.org/models/object_detection/
#             mask_rcnn_inception_v2_coco_2018_01_28.tar.gz
# Config file: https://github.com/opencv/opencv_extra/tree/5.0.0/testdata/dnn

model = "MaskRCNN/frozen_inference_graph.pb"
config = "MaskRCNN/mask_rcnn_inception_v2_coco_2018_01_28.pbtxt"
class_file = "MaskRCNN/mscoco_90_names.txt"
confThreshold = 0.6
maskThreshold = 0.3

try:
    net = cv2.dnn.readNetFromTensorflow(model, config,
                                        extraOutputs=['detection_out_final'])
except cv2.error:
    print("Model file load failed!")
    sys.exit()

try:
    with open(class_file, "rt") as f:
        classNames = f.read().strip().splitlines()
except FileNotFoundError:
    print("Class name file load failed!")
    sys.exit()

def drawBox(img, classId, conf, x1, y1, x2, y2):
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

    blob = cv2.dnn.blobFromImage(img, swapRB=True)
    net.setInput(blob)
    boxes, masks = net.forward(["detection_out_final", "detection_masks"])
    # boxes.shape=(1, 1, 100, 7)
    # masks.shape=(100, 90, 15, 15)

    h, w = img.shape[:2]
    numClasses = masks.shape[1]     # 90
    numDetections = boxes.shape[2]  # 100
    boxesToDraw = []

    for i in range(numDetections):
        box = boxes[0, 0, i]  # box.shape=(7,)
        mask = masks[i]       # mask.shape=(90, 15, 15)
        conf = box[2]
        if conf > confThreshold:
            classId = int(box[1])

            x1 = int(w * box[3])
            y1 = int(h * box[4])
            x2 = int(w * box[5])
            y2 = int(h * box[6])
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            boxesToDraw.append([img, classId, conf, x1, y1, x2, y2])
            classMask = mask[classId]  # classMask.shape=(15, 15)

            classMask = cv2.resize(classMask, (x2 - x1 + 1, y2 - y1 + 1))
            mask2 = (classMask > maskThreshold)

            roi = img[y1:y2+1, x1:x2+1][mask2]
            comp = (0.7 * colors[classId] + 0.3 * roi).astype(np.uint8)
            img[y1:y2+1, x1:x2+1][mask2] = comp

    for box in boxesToDraw:
        drawBox(*box)

    t, _ = net.getPerfProfile()
    inf_time = t * 1000.0 / cv2.getTickFrequency()
    text = f"Inf time: {inf_time:6.2f} ms"
    cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))

    cv2.imshow("img", img)
    cv2.waitKey()

cv2.destroyAllWindows()
