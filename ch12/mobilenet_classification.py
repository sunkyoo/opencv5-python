import sys
import numpy as np
import cv2

# Model file: https://huggingface.co/opencv/image_classification_mobilenet/tree/main
# Classname file: https://github.com/opencv/opencv/tree/5.0.0/samples/data/dnn

model_file = "./MobileNet/image_classification_mobilenetv2_2022apr.onnx"
class_file = "./MobileNet/classification_classes_ILSVRC2012.txt"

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

params = cv2.dnn.Image2BlobParams()
params.scalefactor = (1/(255*0.229), 1/(255*0.224), 1/(255*0.225))
params.size = (224, 224)
params.mean = (255*0.485, 255*0.456, 255*0.406)
params.swapRB = True

filenames = ["space_shuttle.jpg", "beagle.jpg", "cup.jpg", "scooter.jpg"]

for filename in filenames:
    img = cv2.imread(filename)

    if img is None:
        print("Image load failed:", filename)
        continue

    blob = cv2.dnn.blobFromImageWithParams(img, params)
    net.setInput(blob)
    scores = net.forward()

    scores = scores.flatten()
    exp_scores = np.exp(scores - np.max(scores))
    prob = exp_scores / np.sum(exp_scores)
    classId = np.argmax(prob)

    t, _ = net.getPerfProfile()
    inf_time = t * 1000.0 / cv2.getTickFrequency()
    print(f"Inference time: {inf_time} ms ({filename})")

    text = f"{classNames[classId]} ({prob[classId] * 100:5.2f}%)"
    cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))

    cv2.imshow("img", img)
    cv2.waitKey()

cv2.destroyAllWindows()
