import sys
import cv2

src1 = cv2.imread("dog.bmp", cv2.IMREAD_GRAYSCALE)

if src1 is None:
    print("Image load failed!")
    sys.exit()

h, w = src1.shape[:2]
rot = cv2.getRotationMatrix2D((w/2, h/2), 20, 0.8)
src2 = cv2.warpAffine(src1, rot, None)

feature = cv2.SIFT.create()
kp1, desc1 = feature.detectAndCompute(src1, None)
kp2, desc2 = feature.detectAndCompute(src2, None)
print("len(kp1):", len(kp1))
print("len(kp2):", len(kp2))
print("desc1.shape:", desc1.shape)
print("desc2.shape:", desc2.shape)

dst1 = cv2.drawKeypoints(src1, kp1, None,
                         flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
dst2 = cv2.drawKeypoints(src2, kp2, None,
                         flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
