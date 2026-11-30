import sys
import numpy as np
import cv2

src = cv2.imread("sudoku.jpg", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

h, w = src.shape[:2]
num_blocks = 4
bw = (w + num_blocks - 1) // num_blocks
bh = (h + num_blocks - 1) // num_blocks

dst = np.zeros((h, w), dtype=np.uint8)

for y in range(num_blocks):
    for x in range(num_blocks):
        sx = x * bw
        sy = y * bh
        ex = min((x + 1) * bw, w)
        ey = min((y + 1) * bh, h)

        src_blk = src[sy:ey, sx:ex]
        dst_blk = dst[sy:ey, sx:ex]

        cv2.threshold(src_blk, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU, dst_blk)

cv2.imshow("src", src)
cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()
