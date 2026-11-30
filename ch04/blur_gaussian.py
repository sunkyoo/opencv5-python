import sys
import cv2

src = cv2.imread("rose.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

cv2.imshow("src", src)

for sigma in range(1, 6):
    dst = cv2.GaussianBlur(src, None, sigma)

    text = f"sigma = {sigma}"
    cv2.putText(dst, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))

    cv2.imshow("dst", dst)
    cv2.waitKey()

cv2.destroyAllWindows()
