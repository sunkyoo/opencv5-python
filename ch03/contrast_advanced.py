import sys
import numpy as np
import cv2

src = cv2.imread("msm.bmp", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

alpha1 = 1.5
dst1 = alpha1*(src.astype(np.float32) - 128) + 128
dst1 = np.clip(np.round(dst1), 0, 255).astype(np.uint8)
#dst1 = cv2.addWeighted(src, alpha1, src, 0, -128 * alpha1 + 128)

alpha2 = 2.0
dst2 = alpha2*(src.astype(np.float32) - 128) + 128
dst2 = np.clip(np.round(dst2), 0, 255).astype(np.uint8)
#dst2 = cv2.addWeighted(src, alpha2, src, 0, -128 * alpha2 + 128)

cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
