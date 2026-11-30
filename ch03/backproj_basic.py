import sys
import numpy as np
import cv2

src = cv2.imread("cropland.png")

if src is None:
    print("Image load failed!")
    sys.exit()

x, y, w, h = cv2.selectROI(src)

if w == 0 or h == 0:
    print("ROI is not selected!")
    sys.exit()

src_ycrcb = cv2.cvtColor(src, cv2.COLOR_BGR2YCrCb)
crop = src_ycrcb[y:y+h, x:x+w]

channels = [1, 2]
histSize = [256, 256]
ranges = [0, 256, 0, 256]

hist = cv2.calcHist([crop], channels, None, histSize, ranges)
hist = cv2.normalize(cv2.log(hist+1), None, 0, 255, cv2.NORM_MINMAX)
hist_img = hist.astype(np.uint8)

backproj = cv2.calcBackProject([src_ycrcb], channels, hist, ranges, 1)
backproj[backproj <= 30] = 0
dst = cv2.copyTo(src, backproj)

cv2.imshow("hist_img", hist_img)
cv2.imshow("backproj", backproj)
cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
