import sys
import numpy as np
import cv2

src = cv2.imread("HappyFish.jpg")  # 259x194

if src is None:
    print("Image load failed!")
    sys.exit()

h, w = src.shape[:2]
dh, dw = 300, 300

top = (dh - h) // 2
bottom = dh - h - top
left = (dw - w) // 2
right = dw - w - left

dst1 = cv2.copyMakeBorder(src, top, bottom, left, right, cv2.BORDER_CONSTANT)
dst2 = cv2.copyMakeBorder(src, top, bottom, left, right, cv2.BORDER_CONSTANT, 
                          value=(255, 255, 255))

dst3 = np.ones((dh, dw, 3), dtype=np.uint8) * 255
dst3[top:top + h, left:left + w, :] = src[:, :, :]

cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.imshow("dst3", dst3)
cv2.waitKey()
cv2.destroyAllWindows()
