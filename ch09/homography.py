import sys
import numpy as np
import cv2

src1 = cv2.imread("box.png", cv2.IMREAD_GRAYSCALE)
src2 = cv2.imread("box_in_scene.png", cv2.IMREAD_GRAYSCALE)
#src1 = cv2.imread("graf1.png", cv2.IMREAD_GRAYSCALE)
#src2 = cv2.imread("graf3.png", cv2.IMREAD_GRAYSCALE)

if src1 is None or src2 is None:
    print("Image load failed!")
    sys.exit()

feature = cv2.SIFT.create()

kp1, desc1 = feature.detectAndCompute(src1, None)
kp2, desc2 = feature.detectAndCompute(src2, None)

matcher = cv2.BFMatcher.create()
matches = matcher.knnMatch(desc1, desc2, 2)

good_matches = []
for m in matches:
    if m[0].distance < m[1].distance * 0.7:
        good_matches.append(m[0])

print("# of kp1:", len(kp1))
print("# of kp2:", len(kp2))
print("# of matches:", len(matches))
print("# of good_matches:", len(good_matches))

pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC)
print("# of inliers:", cv2.countNonZero(mask))

dst1 = cv2.drawMatches(src1, kp1, src2, kp2, good_matches, None,
                       flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
dst2 = cv2.drawMatches(src1, kp1, src2, kp2, good_matches, None,
                       matchesMask=mask.ravel().tolist(),
                       flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

h, w = src1.shape[:2]
corners1 = np.float32([[0, 0], [0, h-1], [w-1, h-1], [w-1, 0]]).reshape(-1, 1, 2)
corners2 = cv2.perspectiveTransform(corners1, H)
corners2 = corners2 + np.float32([w, 0])

cv2.polylines(dst1, [np.int32(corners2)], True, (0, 255, 0), 2, cv2.LINE_AA)
cv2.polylines(dst2, [np.int32(corners2)], True, (0, 255, 0), 2, cv2.LINE_AA)

cv2.imshow("dst1", dst1)
cv2.imshow("dst2", dst2)
cv2.waitKey()
cv2.destroyAllWindows()
