import sys
import numpy as np
import cv2

src = cv2.imread("tekapo.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

h, w = src.shape[:2]

gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

img = src.copy()
mask = np.zeros((h, w), dtype=np.uint8)

def on_mouse(event, x, y, flags, _param):
    global ptOld
    if event == cv2.EVENT_LBUTTONDOWN:
        ptOld = (x, y)
        cv2.imshow("img", img)
        cv2.imshow("mask", mask)
    elif event == cv2.EVENT_MOUSEMOVE:
        if flags & cv2.EVENT_FLAG_LBUTTON:
            cv2.line(img, ptOld, (x, y), (255, 255, 255), 3, cv2.LINE_8)
            cv2.line(mask, ptOld, (x, y), 255, 3, cv2.LINE_8)
            ptOld = (x, y)
            cv2.imshow("img", img)
            cv2.imshow("mask", mask)

cv2.imshow("img", img)
cv2.imshow("mask", mask)
cv2.setMouseCallback("img", on_mouse)

while True:
    key = cv2.waitKey()
    if key == ord("w"):
        cnt, markers = cv2.connectedComponents(mask)

        cv2.watershed(src, markers)

        colorTab = []
        for i in range(cnt - 1):
            b = np.random.randint(0, 256)
            g = np.random.randint(0, 256)
            r = np.random.randint(0, 256)
            colorTab.append((b, g, r))

        dst = np.zeros((h, w, 3), dtype=np.uint8)

        for y in range(h):
            for x in range(w):
                index = markers[y, x]
                if index == -1:
                    dst[y, x] = (255, 255, 255)
                else:
                    dst[y, x] = colorTab[index - 1]

        dst = cv2.addWeighted(dst, 0.5, gray, 0.5, 0)
        cv2.imshow("dst", dst)
    elif key == ord("r"):
        img = src.copy()
        mask.fill(0)
        cv2.imshow("img", img)
        cv2.imshow("mask", mask)
    elif key == 27:
        break

cv2.destroyAllWindows()