import sys
import numpy as np
import cv2

src = cv2.imread("flowers.jpg")

if src is None:
    print("Image load failed")
    sys.exit()

data = src.reshape(-1, 3).astype(np.float32)
criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

def on_trackbar(pos):
    if pos < 1:
        cv2.setTrackbarPos("K", "dst", 1)
    else:
        _, labels, centers = cv2.kmeans(data, pos, None, criteria, 10, 
                                        cv2.KMEANS_PP_CENTERS)
        centers = centers.astype(np.uint8)
        dst = centers[labels.flatten()].reshape(src.shape)
        
        cv2.imshow("dst", dst)

cv2.imshow("src", src)
cv2.namedWindow("dst")
cv2.createTrackbar("K", "dst", 0, 10, on_trackbar)
cv2.setTrackbarPos("K", "dst", 4)

cv2.waitKey()
cv2.destroyAllWindows()
