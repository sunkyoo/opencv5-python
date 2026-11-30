import sys
import numpy as np
import cv2

src = cv2.imread("nemo.jpg")

if src is None:
    print("Image load failed!")
    sys.exit()

rc = cv2.selectROI(src)

if rc[2] == 0 or rc[3] == 0:
    print("ROI select failed!")
    sys.exit()

mask, bgdModel, fgdModel = cv2.grabCut(src, None, rc, None, None, 1,
                                       cv2.GC_INIT_WITH_RECT)

def on_mouse(event, x, y, flags, _param):
    if event == cv2.EVENT_LBUTTONDOWN:
        cv2.circle(dst, (x, y), 3, (255, 0, 0), -1)
        cv2.circle(mask, (x, y), 3, cv2.GC_FGD, -1)
        cv2.imshow("dst", dst)
    elif event == cv2.EVENT_RBUTTONDOWN:
        cv2.circle(dst, (x, y), 3, (0, 0, 255), -1)
        cv2.circle(mask, (x, y), 3, cv2.GC_BGD, -1)
        cv2.imshow("dst", dst)
    elif event == cv2.EVENT_MOUSEMOVE:
        if flags & cv2.EVENT_FLAG_LBUTTON:
            cv2.circle(dst, (x, y), 3, (255, 0, 0), -1)
            cv2.circle(mask, (x, y), 3, cv2.GC_FGD, -1)
            cv2.imshow("dst", dst)
        elif flags & cv2.EVENT_FLAG_RBUTTON:
            cv2.circle(dst, (x, y), 3, (0, 0, 255), -1)
            cv2.circle(mask, (x, y), 3, cv2.GC_BGD, -1)
            cv2.imshow("dst", dst)

# 0: cv2.GC_BGD, 2: cv2.GC_PR_BGD
mask_bin = np.where((mask == 0) | (mask == 2), 0, 255).astype(np.uint8)
dst = cv2.copyTo(src, mask_bin)
cv2.imshow("dst", dst)
cv2.setMouseCallback("dst", on_mouse)

while True:
    key = cv2.waitKey()
    if key == 13:  # ENTER
        cv2.grabCut(src, mask, None, bgdModel, fgdModel, 1, cv2.GC_INIT_WITH_MASK)
        mask_bin = np.where((mask == 0) | (mask == 2), 0, 255).astype(np.uint8)
        dst = cv2.copyTo(src, mask_bin)
        cv2.imshow("dst", dst)
    elif key == 27:  # ESC
        break

cv2.destroyAllWindows()
