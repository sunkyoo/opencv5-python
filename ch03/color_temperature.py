import sys
import numpy as np
import cv2

src = cv2.imread("airplane.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

b_plane = src[:, :, 0]
g_plane = src[:, :, 1]
r_plane = src[:, :, 2]

r_plane_mod = cv2.add(r_plane, 30)
b_plane_mod = cv2.subtract(b_plane, 30)

dst = np.dstack([b_plane_mod, g_plane, r_plane_mod])

cv2.imshow("src", src)
cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
