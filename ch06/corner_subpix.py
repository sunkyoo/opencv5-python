import sys
import cv2

src = cv2.imread("blox.jpg", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

corners1 = cv2.goodFeaturesToTrack(src, 10, 0.1, 10)

if corners1 is None:
    print("No corners detected!")
    sys.exit()

criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
corners2 = cv2.cornerSubPix(src, corners1.copy(), (5, 5), (-1, -1), criteria)

corners1 = corners1.reshape(-1, 2)  # shape: (N, 1, 2) -> (N, 2)
corners2 = corners2.reshape(-1, 2)  # shape: (N, 1, 2) -> (N, 2)

for (x, y), (rx, ry) in zip(corners1, corners2):
    print(f"({x:6.2f}, {y:6.2f}) -> ({rx:6.2f}, {ry:6.2f})")

scale = 2

dst = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
dst = cv2.cvtColor(dst, cv2.COLOR_GRAY2BGR)

for (x, y), (rx, ry) in zip(corners1, corners2):
    pt1 = (round(x * scale), round(y * scale))
    cv2.circle(dst, pt1, 15, (0, 255, 255), 2, cv2.LINE_AA)

    pt2 = (round(rx * scale), round(ry * scale))
    cv2.circle(dst, pt2, 4, (0, 0, 255), -1, cv2.LINE_AA)

cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
