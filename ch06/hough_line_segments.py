import sys
import numpy as np
import cv2

src = cv2.imread("building.jpg", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

edges = cv2.Canny(src, 50, 150)
lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 160, 
                        minLineLength=50, maxLineGap=5)  # lines.shape=(N, 4)

dst = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

if lines is not None:
    if lines.ndim == 3:
        lines = lines.reshape(-1, 4)  # shape: (N, 1, 4) -> (N, 4)

    for line in lines:
        x1, y1, x2, y2 = line
        cv2.line(dst, (x1, y1), (x2, y2), (0, 0, 255), 2, cv2.LINE_AA)

cv2.imshow("src", src)
cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
