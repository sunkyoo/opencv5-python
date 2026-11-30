import sys
import numpy as np
import cv2

src = cv2.imread("rose.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

cv2.imshow("src", src)

src_f = src.astype(np.float32)

alpha = 1.0
for sigma in range(1, 6):
    blr = cv2.GaussianBlur(src_f, None, sigma)
    dst = np.clip((1 + alpha)*src_f - alpha * blr, 0, 255).astype(np.uint8)

    text = f"sigma = {sigma}"
    cv2.putText(dst, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))

    cv2.imshow("dst", dst)
    cv2.waitKey()

cv2.destroyAllWindows()
