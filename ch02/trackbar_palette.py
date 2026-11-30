import numpy as np
import cv2

img = np.zeros((400, 600, 3), dtype=np.uint8)

def on_rgb_changed(pos):
    r_value = cv2.getTrackbarPos("R Value", "image")
    g_value = cv2.getTrackbarPos("G Value", "image")
    b_value = cv2.getTrackbarPos("B Value", "image")

    img[:] = (b_value, g_value, r_value)
    cv2.imshow("image", img)

cv2.namedWindow("image")
cv2.createTrackbar("R Value", "image", 0, 255, on_rgb_changed)
cv2.createTrackbar("G Value", "image", 0, 255, on_rgb_changed)
cv2.createTrackbar("B Value", "image", 0, 255, on_rgb_changed)
cv2.setTrackbarPos("R Value", "image", 255)

cv2.imshow("image", img)
cv2.waitKey()
cv2.destroyAllWindows()