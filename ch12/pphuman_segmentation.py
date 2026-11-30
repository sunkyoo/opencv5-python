import sys
import numpy as np
import cv2

# Model file: https://huggingface.co/opencv/human_segmentation_pphumanseg

model = "PPHumanSeg/human_segmentation_pphumanseg_2023mar.onnx"
input_size = (192, 192)
image_mean = (0.5, 0.5, 0.5)
image_std = (0.5, 0.5, 0.5)

try:
    net = cv2.dnn.readNet(model, engine=cv2.dnn.ENGINE_CLASSIC)  # OpenCV 5.0
    #net = cv2.dnn.readNet(model)  # OpenCV 5.1
except cv2.error:
    print("Model file load failed!")
    sys.exit()

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera open failed!")
    sys.exit()

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

back = cv2.imread("field.bmp")

if back is None:
    back = np.ones((h, w, 3), np.uint8) * 255
else:
    back = cv2.resize(back, (w, h))

def preprocess(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, input_size)
    image_float = image_resized.astype(np.float32) / 255.0
    image_float -= image_mean
    image_float /= image_std

    blob = cv2.dnn.blobFromImage(image_float)
    return blob

def postprocess(output, target_size):
    fore = cv2.resize(output[0, 1], target_size)
    fore = (fore * 255).astype(np.uint8)
    _, mask = cv2.threshold(fore, 128, 255, cv2.THRESH_BINARY)
    return mask

while True:
    ret, frame = cap.read()

    if not ret:
        break

    blob = preprocess(frame)
    net.setInput(blob)
    output = net.forward()  # output.shape=(1, 2, 192, 192), output.dtype=float32

    mask = postprocess(output, (w, h))  # mask.shape=(h, w), mask.dtype=uint8

    dst = back.copy()
    cv2.copyTo(frame, mask, dst)

    t, _ = net.getPerfProfile()
    inf_time = t * 1000.0 / cv2.getTickFrequency()
    text = f"Inf time: {inf_time:6.2f} ms"
    cv2.putText(dst, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))

    cv2.imshow("mask", mask)
    cv2.imshow("dst", dst)

    if cv2.pollKey() == 27:
        break

cap.release()
cv2.destroyAllWindows()
