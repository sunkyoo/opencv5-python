import sys
import cv2

src = cv2.imread("rose.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

def on_brightness(pos):
    dst = cv2.add(src, pos - 100)
    cv2.imshow("dst", dst)

cv2.namedWindow("dst")
cv2.createTrackbar("brightness", "dst", 0, 200, on_brightness)
cv2.setTrackbarPos("brightness", "dst", 100)
cv2.waitKey()
cv2.destroyAllWindows()
