import sys
import cv2

src = cv2.imread("cubes.jpg", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

def on_trackbar(pos):
    th1 = cv2.getTrackbarPos("threshold1", "dst")
    th2 = cv2.getTrackbarPos("threshold2", "dst")

    dst = cv2.Canny(src, th1, th2)
    cv2.imshow("dst", dst)

cv2.imshow("src", src)

cv2.namedWindow("dst")
cv2.createTrackbar("threshold1", "dst", 0, 300, on_trackbar)
cv2.createTrackbar("threshold2", "dst", 0, 300, on_trackbar)
cv2.setTrackbarPos("threshold1", "dst", 50)
cv2.setTrackbarPos("threshold2", "dst", 100)

cv2.waitKey()
cv2.destroyAllWindows()
