import sys
import numpy as np
import cv2

# Define skin color histogram in Cr-Cb color space
ref = cv2.imread("skin_ref.png", cv2.IMREAD_COLOR)
mask = cv2.imread("skin_mask.bmp", cv2.IMREAD_GRAYSCALE)

if ref is None or mask is None:
    print("Image load failed!")
    sys.exit()

ref_ycrcb = cv2.cvtColor(ref, cv2.COLOR_BGR2YCrCb)

channels = [1, 2]
histSize = [256, 256]
ranges = [0, 256, 0, 256]

hist = cv2.calcHist([ref_ycrcb], channels, mask, histSize, ranges)
hist = cv2.normalize(cv2.log(hist+1), None, 0, 255, cv2.NORM_MINMAX)
hist_img = hist.astype(np.uint8)

cv2.imshow("ref", ref)
cv2.imshow("mask", mask)
cv2.imshow("hist_img", hist_img)
cv2.waitKey()
cv2.destroyAllWindows()

# Detect skin region by histogram backprojection
src = cv2.imread("kids.png", cv2.IMREAD_COLOR)

if src is None:
    print("Image load failed!")
    sys.exit()

src_ycrcb = cv2.cvtColor(src, cv2.COLOR_BGR2YCrCb)
backproj = cv2.calcBackProject([src_ycrcb], channels, hist, ranges, 1)
backproj[backproj <= 30] = 0
dst = cv2.copyTo(src, backproj)

cv2.imshow("src", src)
cv2.imshow("backproj", backproj)
cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
