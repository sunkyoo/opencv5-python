import sys
import numpy as np
import cv2

# Model file: https://huggingface.co/opencv/opencv_contribution/tree/main/yolov3
# Classname file: https://github.com/opencv/opencv/tree/5.0.0/samples/data/dnn

model_file = "YOLOv3/yolov3.onnx"
class_file = "YOLOv3/object_detection_classes_yolo.txt"
scale_factor = 1/255.
blob_width, blob_height = 416, 416
confThreshold = 0.5
nmsThreshold = 0.4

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

colors = np.random.uniform(0, 256, size=(len(classNames), 3))

output_layers = net.getUnconnectedOutLayersNames()
# output_layers = ('boxes', 'confs')

filenames = ["dog.jpg", "horses.jpg", "person.jpg", "broadway.jpg"]

for filename in filenames:
    img = cv2.imread(filename)

    if img is None:
        print("Image load failed:", filename)
        continue

    blob = cv2.dnn.blobFromImage(img, scalefactor=scale_factor,
                                 size=(blob_width, blob_height),
                                 swapRB=True)
    net.setInput(blob)
    outs = net.forward(output_layers)

    # outs[0]: boxes, shape=(1, N, 1, 4), N=10647
    # outs[1]: confidences, shape=(1, N, 80)

    box_array = outs[0].reshape(-1, 4)                 # (N, 4)
    conf_array = outs[1].reshape(-1, len(classNames))  # (N, 80)

    img_h, img_w = img.shape[:2]

    boxes = []
    confidences = []
    class_ids = []

    for box, scores in zip(box_array, conf_array):
        class_id = np.argmax(scores)
        confidence = scores[class_id]

        if confidence < confThreshold:
            continue

        x1 = round(box[0] * img_w)
        y1 = round(box[1] * img_h)
        x2 = round(box[2] * img_w)
        y2 = round(box[3] * img_h)

        boxes.append([x1, y1, x2 - x1, y2 - y1])
        confidences.append(float(confidence))
        class_ids.append(int(class_id))

    indices = cv2.dnn.NMSBoxesBatched(boxes, confidences, class_ids,
                                      confThreshold, nmsThreshold)

    for i in indices:
        sx, sy, bw, bh = boxes[i]
        color = colors[class_ids[i]]
        label = f"{classNames[class_ids[i]]}: {confidences[i]:.2f}"

        cv2.rectangle(img, (sx, sy, bw, bh), color, 2)
        cv2.putText(img, label, (sx, sy - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 1, cv2.LINE_AA)

    t, _ = net.getPerfProfile()
    inf_time = t * 1000.0 / cv2.getTickFrequency()
    text = f"Inf time: {inf_time:6.2f} ms"
    cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))

    cv2.imshow("img", img)
    cv2.waitKey()

cv2.destroyAllWindows()