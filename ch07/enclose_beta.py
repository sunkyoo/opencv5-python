import sys
import numpy as np
import cv2

src = cv2.imread("beta.bmp", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()
    
contours, _ = cv2.findContours(src, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
points = contours[0]

dst = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)

rc = cv2.boundingRect(points)
cv2.rectangle(dst, rc, (0, 0, 255), 2)

rot = cv2.minAreaRect(points)
box = cv2.boxPoints(rot).astype(np.int32)
cv2.polylines(dst, [box], True, (0, 255, 0), 2, cv2.LINE_AA)
print(f"rotation angle: {rot[2]:6.3f}")

(cx, cy), radius = cv2.minEnclosingCircle(points)
cv2.circle(dst, (int(cx), int(cy)), int(radius), (0, 255, 255), 2, cv2.LINE_AA)

cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()