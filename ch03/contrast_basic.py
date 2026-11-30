import sys
import numpy as np
import cv2

src = cv2.imread("msm.bmp", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

dst1 = np.clip(np.round(src.astype(np.float32) * 0.5), 0, 255).astype(np.uint8)
dst2 = np.clip(np.round(src.astype(np.float32) * 2.0), 0, 255).astype(np.uint8)
#dst1 = cv2.multiply(src, 0.5)
#dst2 = cv2.multiply(src, 0.5)

cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
