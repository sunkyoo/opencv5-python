import sys
import cv2

src1 = cv2.imread("cube1.jpg")
src2 = cv2.imread("cube2.jpg")

if src1 is None or src2 is None:
    print("Image load failed!")
    sys.exit()

gray1 = cv2.cvtColor(src1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(src2, cv2.COLOR_BGR2GRAY)

pts1 = cv2.goodFeaturesToTrack(gray1, 50, 0.01, 10)  # pts1.shape=(N, 1, 2)
pts2, status, err = cv2.calcOpticalFlowPyrLK(gray1, gray2, pts1, None)

good_pts1 = pts1[(status == 1) & (err < 50)]  # good_pts1.shape=(K, 2). (K<=N)
good_pts2 = pts2[(status == 1) & (err < 50)]

print(pts1.shape, pts2.shape, status.shape, good_pts1.shape, good_pts2.shape)

dst = cv2.addWeighted(src1, 0.5, src2, 0.5, 0)

for p1, p2 in zip(good_pts1, good_pts2):
    p1 = tuple(p1.astype(int))
    p2 = tuple(p2.astype(int))
    cv2.circle(dst, p1, 4, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(dst, p2, 4, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.arrowedLine(dst, p1, p2, (0, 255, 0), 2, cv2.LINE_AA)

cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
