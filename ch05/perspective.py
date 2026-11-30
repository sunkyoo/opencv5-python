import sys
import numpy as np
import cv2

src = cv2.imread("card.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

cpy = src.copy()
points = []

def on_mouse_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))

        cv2.circle(cpy, (x, y), 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.imshow("src", cpy)
        
        if len(points) == 4:
            dw, dh = 200, 300

            src_pts = np.array(points, dtype=np.float32)
            dst_pts = np.array([[0, 0], [dw-1, 0], [dw-1, dh-1], [0, dh-1]], 
                               dtype=np.float32)
            pers_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
            dst = cv2.warpPerspective(src, pers_mat, (dw, dh))
            cv2.imshow("dst", dst)

cv2.namedWindow("src")
cv2.setMouseCallback("src", on_mouse_click)
cv2.imshow("src", cpy)
cv2.waitKey()
cv2.destroyAllWindows()
