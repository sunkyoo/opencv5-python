import sys
import numpy as np
import cv2

model = "mnist_tf.onnx"
#model = "mnist_torch.onnx"

try:
    net = cv2.dnn.readNet(model)
except cv2.error:
    print(f"Model file load failed: {model}")
    sys.exit()

def on_mouse(event, x, y, flags, _):
    global oldx, oldy

    if event == cv2.EVENT_LBUTTONDOWN:
        oldx, oldy = x, y
    elif event == cv2.EVENT_MOUSEMOVE:
        if flags & cv2.EVENT_FLAG_LBUTTON:
            cv2.line(img, (oldx, oldy), (x, y), (255, 255, 255), 40, cv2.LINE_AA)
            oldx, oldy = x, y
            cv2.imshow("img", img)

def norm_digit(img):
    m = cv2.moments(img)
    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]
    h, w = img.shape[:2]
    aff = np.array([[1, 0, w/2 - cx], [0, 1, h/2 - cy]], dtype=np.float32)
    dst = cv2.warpAffine(img, aff, None)

    y_indices, _ = np.where(dst > 128)
    min_y, max_y = np.min(y_indices), np.max(y_indices)
    obj_h = max_y - min_y + 1
    scale = 250 / obj_h
    aff = cv2.getRotationMatrix2D((w//2, h//2), 0, scale)
    dst = cv2.warpAffine(dst, aff, None)

    return dst

img = np.zeros((400, 400), dtype=np.uint8)

cv2.imshow("img", img)
cv2.setMouseCallback("img", on_mouse)

while True:
    key = cv2.waitKey()

    if key == ord(" "):
        if cv2.countNonZero(img) == 0:
            continue

        blob = cv2.dnn.blobFromImage(norm_digit(img), scalefactor=1/255., size=(28, 28))
        net.setInput(blob)
        out = net.forward()  # out.shape=(1, 10), out.dtype=float32

        # Uncomment the line below if using 'mnist_torch.onnx'.
        #out = np.exp(out) / np.sum(np.exp(out), axis=1, keepdims=True)

        _, maxVal, _, maxLoc = cv2.minMaxLoc(out)
        digit = maxLoc[0]
        prob = maxVal * 100

        disp = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        text = f"{digit} ({prob:4.2f}%)"
        cv2.putText(disp, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255))
        cv2.imshow("img", disp)
    elif key == ord("c"):
        img.fill(0)
        cv2.imshow("img", img)
    elif key == ord("q") or key == 27:
        break

cv2.destroyAllWindows()
