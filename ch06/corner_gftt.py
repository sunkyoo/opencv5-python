import sys
import numpy as np
import cv2

src = cv2.imread("building.jpg", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

corners = cv2.goodFeaturesToTrack(src, 0, 0.1, 10)  # (N, 1, 2), np.float32

dst = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)

if corners is not None:
    corners = corners.reshape(-1, 2).astype(np.int32)  # (N, 2), np.int32

    for corner in corners:
        x, y = corner
        cv2.circle(dst, (x, y), 5, (0, 0, 255), 1, cv2.LINE_AA)

cv2.imshow("src", src)
cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
