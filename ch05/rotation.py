import sys
import cv2

src = cv2.imread("tekapo.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

center = (src.shape[1] / 2, src.shape[0] / 2)

def on_angle_change(pos):
    rot = cv2.getRotationMatrix2D(center, pos, 1)
    dst = cv2.warpAffine(src, rot, None)
    cv2.imshow("dst", dst)

cv2.namedWindow("dst")
cv2.createTrackbar("degree", "dst", 0, 360, on_angle_change)
on_angle_change(0)

cv2.waitKey()
cv2.destroyAllWindows()
