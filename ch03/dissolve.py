import sys
import cv2

src1 = cv2.imread("field.bmp")
src2 = cv2.imread("airplane.bmp")

if src1 is None or src2 is None:
    print("Image load failed!")
    sys.exit()

def on_trackbar(pos):
    beta = pos / 100.0
    alpha = 1.0 - beta
    dst = cv2.addWeighted(src1, alpha, src2, beta, 0)
    cv2.imshow("dst", dst)

cv2.namedWindow("dst")
cv2.createTrackbar("step", "dst", 0, 100, on_trackbar)

cv2.imshow("dst", src1)
cv2.waitKey()
cv2.destroyAllWindows()