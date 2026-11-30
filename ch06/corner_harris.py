import sys
import cv2

src = cv2.imread("blox.jpg", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

response = cv2.cornerHarris(src, 3, 3, 0.04)

dst1 = cv2.normalize(response, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8UC1)

dst2 = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
dst2[dst1 > 120] = (0, 0, 255)

cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
