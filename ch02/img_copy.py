import sys
import numpy as np
import cv2

img1 = cv2.imread("cat.bmp")

if img1 is None:
    print("Image load failed!")
    sys.exit()

img2 = img1
img3 = img1.copy()
#img3 = np.copy(img1)
#img3 = cv2.copyTo(img1, None)

img1[:, :] = (0, 255, 255)

cv2.imshow("img1", img1)
cv2.imshow("img2", img2)
cv2.imshow("img3", img3)
cv2.waitKey()
cv2.destroyAllWindows()
