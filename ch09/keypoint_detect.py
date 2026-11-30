import sys
import cv2

src = cv2.imread("dog.bmp", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

sift = cv2.SIFT.create()
kp1, desc1 = sift.detectAndCompute(src, None)
print("len(kp1):", len(kp1))
print("desc1.shape:", desc1.shape)
print("desc1.dtype:", desc1.dtype)

orb = cv2.ORB.create()
kp2, desc2 = orb.detectAndCompute(src, None)
print("len(kp2):", len(kp2))
print("desc2.shape:", desc2.shape)
print("desc2.dtype:", desc2.dtype)

dst1 = cv2.drawKeypoints(src, kp1, None)
dst2 = cv2.drawKeypoints(src, kp1, None,
                         flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
dst3 = cv2.drawKeypoints(src, kp2, None,
                         flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.imshow("dst3", dst3)
cv2.waitKey()
cv2.destroyAllWindows()
