import sys
import numpy as np
import cv2

src = cv2.imread("coins.jpg")

if src is None:
    print("Image load failed!")
    sys.exit()

gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

# cv2.HOUGH_GRADIENT
blurred = cv2.GaussianBlur(gray, None, 1.0)
circles1 = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, 1, 50,
                            param1=150, param2=30)  # circles1.shape=(1, N, 3)

dst1 = src.copy()

if circles1 is not None:
    for circle in circles1[0, :]:
        cx, cy, radius = np.uint16(np.around(circle))
        cv2.circle(dst1, (cx, cy), radius, (0, 0, 255), 2, cv2.LINE_AA)

# cv2.HOUGH_GRADIENT_ALT
circles2 = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT_ALT, 1, 50,
                            param1=300, param2=0.9)  # circles2.shape=(1, N, 3)

dst2 = src.copy()

if circles2 is not None:
    for circle in circles2[0, :]:
        cx, cy, radius = np.uint16(np.around(circle))
        cv2.circle(dst2, (cx, cy), radius, (0, 0, 255), 2, cv2.LINE_AA)

cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()