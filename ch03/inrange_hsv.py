import sys
import cv2

src = cv2.imread("candies.png", cv2.IMREAD_COLOR)

if src is None:
    print("Image load failed!")
    sys.exit()

cv2.imshow("src", src)

src_hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
src_gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
src_gray = cv2.cvtColor(src_gray, cv2.COLOR_GRAY2BGR)

def on_hsv_changed(pos):
    lower_h = cv2.getTrackbarPos("Lower H", "mask")
    upper_h = cv2.getTrackbarPos("Upper H", "mask")
    lower_s = cv2.getTrackbarPos("Lower S", "mask")
    upper_s = cv2.getTrackbarPos("Upper S", "mask")

    lowerb = (lower_h, lower_s, 0)
    upperb = (upper_h, upper_s, 255)
    mask = cv2.inRange(src_hsv, lowerb, upperb)

    dst = src_gray.copy()
    cv2.copyTo(src, mask, dst)

    cv2.imshow("mask", mask)
    cv2.imshow("dst", dst)

cv2.namedWindow("mask")
cv2.createTrackbar("Lower H", "mask", 0, 179, on_hsv_changed)
cv2.createTrackbar("Upper H", "mask", 0, 179, on_hsv_changed)
cv2.createTrackbar("Lower S", "mask", 0, 255, on_hsv_changed)
cv2.createTrackbar("Upper S", "mask", 0, 255, on_hsv_changed)
cv2.setTrackbarPos("Lower H", "mask", 15)
cv2.setTrackbarPos("Upper H", "mask", 40)
cv2.setTrackbarPos("Lower S", "mask", 150)
cv2.setTrackbarPos("Upper S", "mask", 255)

cv2.waitKey()
cv2.destroyAllWindows()
