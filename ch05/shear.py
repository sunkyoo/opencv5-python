import sys
import numpy as np
import cv2

src = cv2.imread("tekapo.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

aff1 = np.array([[1, 0.5, 0], [0, 1, 0]], dtype=np.float32)
aff2 = np.array([[1, 0, 0], [0.1, 1, 0]], dtype=np.float32)

h, w = src.shape[:2]
dst1 = cv2.warpAffine(src, aff1, None)
dst2 = cv2.warpAffine(src, aff2, (w, h + int(w*0.1)))

cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
