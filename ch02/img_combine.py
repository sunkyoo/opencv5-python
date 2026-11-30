import sys
import cv2

src = cv2.imread("HappyFish.jpg")

if src is None:
    print("Image load failed!")
    sys.exit()

dst1 = cv2.hconcat([src, src, src])
dst2 = cv2.vconcat([dst1, dst1])
dst3 = cv2.repeat(src, 3, 2)

#cv2.imshow("src", src)
cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.imshow("dst3", dst3)
cv2.waitKey()
cv2.destroyAllWindows()
