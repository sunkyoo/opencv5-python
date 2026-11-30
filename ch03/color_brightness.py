import sys
import numpy as np
import cv2

src = cv2.imread("butterfly.jpg")

if src is None:
    print("Image load failed!")
    sys.exit()

src_ycrcb = cv2.cvtColor(src, cv2.COLOR_BGR2YCrCb)

def on_brightness(pos):
    y_mod = cv2.add(src_ycrcb[:, :, 0], pos - 100)
    dst_ycrcb = np.dstack([y_mod, src_ycrcb[:, :, 1], src_ycrcb[:, :, 2]])
    dst = cv2.cvtColor(dst_ycrcb, cv2.COLOR_YCrCb2BGR)
    cv2.imshow("dst", dst)

cv2.namedWindow("dst")
cv2.createTrackbar("brightness", "dst", 0, 200, on_brightness)
cv2.setTrackbarPos("brightness", "dst", 100)
cv2.waitKey()
cv2.destroyAllWindows()
