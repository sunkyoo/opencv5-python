import sys
import cv2

src = cv2.imread("building.jpg", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

fast = cv2.FastFeatureDetector_create(60)
keypoints = fast.detect(src)  # keypoints: tuple of cv2.KeyPoint

dst = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)

for kp in keypoints:
    x, y = int(kp.pt[0]), int(kp.pt[1])
    cv2.circle(dst, (x, y), 5, (0, 0, 255), 1, cv2.LINE_AA)

cv2.imshow("src", src)
cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
