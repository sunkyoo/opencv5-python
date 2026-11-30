import sys
import cv2

filename = "neutrophils.png"

if len(sys.argv) > 1:
    filename = sys.argv[1]

src = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

cv2.imshow("src", src)

def on_threshold(pos):
    _, dst = cv2.threshold(src, pos, 255, cv2.THRESH_BINARY)
    cv2.imshow("dst", dst)

th, dst = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

cv2.imshow("dst", dst)
cv2.createTrackbar("Threshold", "dst", 0, 255, on_threshold)
cv2.setTrackbarPos("Threshold", "dst", int(th))
cv2.waitKey()
cv2.destroyAllWindows()
