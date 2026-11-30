import sys
import numpy as np
import cv2

# Model file: https://huggingface.co/onnxmodelzoo/googlenet-12
# Classname file: https://github.com/opencv/opencv/tree/5.0.0/samples/data/dnn

try:
    net = cv2.dnn.readNet("./GoogLeNet/googlenet-12.onnx")
except cv2.error:
    print("Model file load failed!")
    sys.exit()

try:
    with open("./GoogLeNet/classification_classes_ILSVRC2012.txt", "rt") as f:
        classNames = f.read().strip().splitlines()
except FileNotFoundError:
    print("Class name file load failed!")
    sys.exit()

filenames = ["space_shuttle.jpg", "beagle.jpg", "cup.jpg", "scooter.jpg"]

for filename in filenames:
    img = cv2.imread(filename)

    if img is None:
        print("Image load failed:", filename)
        continue

    blob = cv2.dnn.blobFromImage(img, scalefactor=1,
                                 size=(224, 224),
                                 mean=(103.939, 116.779, 123.68),
                                 swapRB=False)
    net.setInput(blob)
    prob = net.forward()

    prob = prob.flatten()
    classId = np.argmax(prob)

    t, _ = net.getPerfProfile()
    inf_time = t * 1000.0 / cv2.getTickFrequency()
    print(f"Inference time: {inf_time} ms ({filename})")

    text = f"{classNames[classId]} ({prob[classId] * 100:5.2f}%)"
    cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))

    cv2.imshow("img", img)
    cv2.waitKey()

cv2.destroyAllWindows()
