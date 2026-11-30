import sys
import cv2

src = cv2.imread("airplane.bmp")
mask = cv2.imread("airplane_mask.bmp", cv2.IMREAD_GRAYSCALE)
dst = cv2.imread("field.bmp")

if src is None or mask is None or dst is None:
    print("Image load failed!")
    sys.exit()

cv2.copyTo(src, mask, dst)  # dst[mask > 0] = src[mask > 0]

cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
