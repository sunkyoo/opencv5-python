import sys
import cv2

src = cv2.imread("cat.bmp")
logo = cv2.imread("opencv-logo-white.png", cv2.IMREAD_UNCHANGED)

if src is None or logo is None:
    print("Image load failed!")
    sys.exit()

mask = logo[:, :, 3]    # mask image from alpha channel
logo = logo[:, :, 0:3]  # logo image from BGR channels

sx, sy = 30, 20
h, w = logo.shape[:2]
crop = src[sy:sy+h, sx:sx+w]

cv2.copyTo(logo, mask, crop)
#crop[mask > 0] = logo[mask > 0]

cv2.imshow("src", src)
cv2.waitKey()
cv2.destroyAllWindows()
