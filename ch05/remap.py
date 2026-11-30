import sys
import numpy as np
import cv2

src = cv2.imread("tekapo.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

h, w = src.shape[:2]
center_x, center_y = w / 2, h / 2

def generate_map(idx):
    if idx == 0:
        map_y, map_x = np.indices((h, w), dtype=np.float32)
        map_x = map_x - 100
        map_y = map_y - 50
    elif idx == 1:
        map_y, map_x = np.indices((h // 2, w // 2), dtype=np.float32)
        map_x = map_x * 2
        map_y = map_y * 2
    elif idx == 2:
        map_y, map_x = np.indices((h, w), dtype=np.float32)
        map_y = map_y + 20 * np.sin(map_x / 40.0)
    elif idx == 3:
        map_y, map_x = np.indices((h, w), dtype=np.float32)

        map_x = map_x - center_x
        map_y = map_y - center_y
        r_squared = map_x**2 + map_y**2

        k1 = 0.000005  # distortion coefficient
        map_x = map_x * (1 + k1 * r_squared) + center_x
        map_y = map_y * (1 + k1 * r_squared) + center_y

    return map_x, map_y

idx = 0
while True:
    map_x, map_y = generate_map(idx)
    idx = (idx + 1) % 4

    dst = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR)
    cv2.imshow("dst", dst)
    if cv2.waitKey() == 27:
        break

cv2.destroyAllWindows()
