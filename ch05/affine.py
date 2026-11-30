import sys
import numpy as np
import cv2

src = cv2.imread("tekapo.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

h, w = src.shape[:2]
src_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1]], np.float32)
dst_pts = np.array([[50, 50], [w - 100, 100], [w - 50, h - 50]], np.float32)

aff_mat = cv2.getAffineTransform(src_pts, dst_pts)
dst = cv2.warpAffine(src, aff_mat, None)

cv2.imshow("src", src)
cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()