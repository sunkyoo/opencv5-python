import cv2
import numpy as np

filenames = ["spade1.bmp", "spade2.bmp", "spade3.bmp"]

for filename in filenames:
    src = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)

    if src is None:
        print("Image open failed!")
        continue
    
    _, bin = cv2.threshold(src, 128, 255, cv2.THRESH_BINARY)

    moments = cv2.moments(bin, True)

    cx = round(moments["m10"] / moments["m00"])
    cy = round(moments["m01"] / moments["m00"])
    
    mu20 = moments["mu20"]
    mu02 = moments["mu02"]
    mu11 = moments["mu11"]
    theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
    angle = theta * 180 / np.pi + 90
    
    h, w = src.shape[:2]
    trans = np.float32([[1, 0, w/2 - cx], [0, 1, h/2 - cy]])
    dst = cv2.warpAffine(src, trans, None)
    
    rot = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    dst = cv2.warpAffine(dst, rot, None)

    y_indices, x_indices = np.where(dst > 128)
    min_y, max_y = np.min(y_indices), np.max(y_indices)
    obj_h = max_y - min_y + 1
    scale = 300 / obj_h
    aff = cv2.getRotationMatrix2D((w//2, h//2), 0, scale)
    dst = cv2.warpAffine(dst, aff, None)
    
    cv2.imshow("src", src)
    cv2.imshow("dst", dst)
    cv2.waitKey()

cv2.destroyAllWindows()
