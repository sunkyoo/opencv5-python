import sys
import numpy as np
import cv2

src = cv2.imread("tekapo.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

h, w = src.shape[:2]
aff = np.array([[1, 0, 100], [0, 1, 50]], dtype=np.float32)

dst1 = cv2.warpAffine(src, aff, None)
dst2 = cv2.warpAffine(src, aff, (w + 200, h + 100))

cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
