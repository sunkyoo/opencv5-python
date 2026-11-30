import sys
import numpy as np
import cv2

src = cv2.imread("pepper.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

dst1 = np.zeros_like(src)
dst1[:, :, 0] = cv2.equalizeHist(src[:, :, 0])
dst1[:, :, 1] = cv2.equalizeHist(src[:, :, 1])
dst1[:, :, 2] = cv2.equalizeHist(src[:, :, 2])

src_ycrcb = cv2.cvtColor(src, cv2.COLOR_BGR2YCrCb)
src_ycrcb[:, :, 0] = cv2.equalizeHist(src_ycrcb[:, :, 0])
dst2 = cv2.cvtColor(src_ycrcb, cv2.COLOR_YCrCb2BGR)

cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
