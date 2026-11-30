import sys
import cv2

src1 = cv2.imread("dog.bmp", cv2.IMREAD_GRAYSCALE)

if src1 is None:
    print("Image load failed!")
    sys.exit()

h, w = src1.shape[:2]
rot = cv2.getRotationMatrix2D((w/2, h/2), 20, 0.8)
src2 = cv2.warpAffine(src1, rot, None)

sift = cv2.SIFT.create(200)

kp1, desc1 = sift.detectAndCompute(src1, None)
kp2, desc2 = sift.detectAndCompute(src2, None)

matcher1 = cv2.BFMatcher.create()
matches1 = matcher1.match(desc1, desc2)

matcher2 = cv2.BFMatcher.create(crossCheck=True)
matches2 = matcher2.match(desc1, desc2)

print("# of kp1:", len(kp1))
print("# of kp2:", len(kp2))
print("# of matches1:", len(matches1))
print("# of matches2:", len(matches2))

dst1 = cv2.drawMatches(src1, kp1, src2, kp2, matches1, None)
dst2 = cv2.drawMatches(src1, kp1, src2, kp2, matches1, None,
                       flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS)
dst3 = cv2.drawMatches(src1, kp1, src2, kp2, matches2, None,
                       flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS)

cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.imshow("dst3", dst3)
cv2.waitKey()
cv2.destroyAllWindows()
