import sys
import cv2
import random

src = cv2.imread("cat.bmp", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

h, w = src.shape[:2]

for _ in range(int(w * h * 0.05)):
    x = random.randint(0, w - 1)
    y = random.randint(0, h - 1)
    src[y, x] = random.choice([0, 255])

dst1 = cv2.GaussianBlur(src, None, 2)
dst2 = cv2.medianBlur(src, 3)

cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
