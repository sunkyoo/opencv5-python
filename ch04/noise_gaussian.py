import sys
import numpy as np
import cv2

src = cv2.imread("bridge.bmp", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

cv2.imshow("src", src)

for stddev in (10, 20, 30):
    noise = np.zeros_like(src, dtype=np.float32)
    cv2.randn(noise, 0, stddev)

    dst = cv2.add(src, noise, dtype=cv2.CV_8U)

    text = f"stddev = {stddev}"
    cv2.putText(dst, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0))

    cv2.imshow("dst", dst)
    cv2.waitKey()

cv2.destroyAllWindows()
