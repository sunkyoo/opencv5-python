import sys
import cv2

src1 = cv2.imread("box.png", cv2.IMREAD_GRAYSCALE)
src2 = cv2.imread("box_in_scene.png", cv2.IMREAD_GRAYSCALE)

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

dst = cv2.drawMatches(src1, kp1, src2, kp2, good_matches, None,
                      flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS)

cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
