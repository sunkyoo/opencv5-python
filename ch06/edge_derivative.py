import sys
import numpy as np
import cv2

src = cv2.imread("cubes.jpg", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

dx = np.array([[-1, 0, 1]], np.float32)
dy = np.array([[-1], [0], [1]], np.float32)

dst1 = cv2.filter2D(src, -1, dx, delta=128)
dst2 = cv2.filter2D(src, -1, dy, delta=128)

cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
