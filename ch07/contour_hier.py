import sys
import random
import numpy as np
import cv2

src = cv2.imread("contours.bmp", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

h, w = src.shape[:2]

def generate_dst(w, h, contours, hier):
    dst = np.zeros((h, w, 3), np.uint8)

    idx = 0
    while idx >= 0:
        c = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        cv2.drawContours(dst, contours, idx, c, -1, hierarchy=hier)
        idx = hier[0, idx, 0]

    return dst

contours1, hier1 = cv2.findContours(src, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
contours2, hier2 = cv2.findContours(src, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

dst1 = generate_dst(w, h, contours1, hier1)
dst2 = generate_dst(w, h, contours2, hier2)

cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
