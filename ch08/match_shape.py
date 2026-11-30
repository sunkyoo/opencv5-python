import sys
import cv2

obj = cv2.imread("spades.png", cv2.IMREAD_GRAYSCALE)
src = cv2.imread("symbols.png", cv2.IMREAD_GRAYSCALE)

if src is None or obj is None:
    print("Image load failed!")
    sys.exit()

_, obj_bin = cv2.threshold(obj, 128, 255, cv2.THRESH_BINARY_INV)
obj_contours, _ = cv2.findContours(obj_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
obj_pts = obj_contours[0]

_, src_bin = cv2.threshold(src, 128, 255, cv2.THRESH_BINARY_INV)
contours, _ = cv2.findContours(src_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

dst = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)

for pts in contours:
    if cv2.contourArea(pts) < 1000:
        continue

    dist = cv2.matchShapes(obj_pts, pts, cv2.CONTOURS_MATCH_I3, 0)

    clr = (255, 0, 0)
    if dist < 0.1:  # distance threshold
        clr = (0, 0, 255)

    rc = cv2.boundingRect(pts)
    cv2.rectangle(dst, rc, clr, 2)
    cv2.putText(dst, str(round(dist, 4)), (rc[0], rc[1] - 4), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, clr)

cv2.imshow("obj", obj)
cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
