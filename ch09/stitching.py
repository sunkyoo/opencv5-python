import glob
import sys
import cv2

jpg_files = glob.glob("./data/*.jpg")

imgs = []
for filename in jpg_files:
    img = cv2.imread(filename)

    if img is None:
        print("Image load failed!", filename)
        sys.exit()

    imgs.append(img)

stitcher = cv2.Stitcher.create()
status, dst = stitcher.stitch(imgs)

if status != cv2.STITCHER_OK:
    print("Stitch failed!")
    sys.exit()

cv2.imwrite("result.jpg", dst)

cv2.namedWindow("dst", cv2.WINDOW_NORMAL)
cv2.resizeWindow("dst", 1600, 400)
cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
