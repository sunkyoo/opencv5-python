import sys
import numpy as np
import cv2

src = cv2.imread("bridge.bmp", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

noise = np.zeros_like(src, dtype=np.float32)
cv2.randn(noise, 0, 10)
src = cv2.add(src, noise, dtype=cv2.CV_8U)

dst1 = cv2.GaussianBlur(src, None, 3)
dst2 = cv2.bilateralFilter(src, -1, 20, 5)

cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
