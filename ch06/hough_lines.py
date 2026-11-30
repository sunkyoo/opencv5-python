import sys
import numpy as np
import cv2

src = cv2.imread("building.jpg", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

edges = cv2.Canny(src, 50, 150)
lines = cv2.HoughLines(edges, 1, np.pi / 180, 250)  # lines.shape=(N, 1, 2)

dst = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

if lines is not None:
    for line in lines:
        rho, theta = line[0]
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        x0, y0 = rho * cos_t, rho * sin_t
        alpha = 1000
        x1, y1 = int(x0 - alpha * sin_t), int(y0 + alpha * cos_t)
        x2, y2 = int(x0 + alpha * sin_t), int(y0 - alpha * cos_t)
        cv2.line(dst, (x1, y1), (x2, y2), (0, 0, 255), 2, cv2.LINE_AA)

cv2.imshow("src", src)
cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
