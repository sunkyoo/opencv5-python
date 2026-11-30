import sys
import cv2
from matplotlib import pyplot as plt

src1 = cv2.imread("cat.bmp", cv2.IMREAD_GRAYSCALE)
src2 = cv2.imread("whitebox.bmp", cv2.IMREAD_GRAYSCALE)

if src1 is None or src2 is None:
    print("Image load failed!")
    sys.exit()

dst1 = cv2.bitwise_and(src1, src2)
dst2 = cv2.bitwise_or(src1, src2)
dst3 = cv2.bitwise_xor(src1, src2)
dst4 = cv2.bitwise_not(src1)

plt.figure("Logical_op", figsize=(12, 6))
plt.subplot(231), plt.axis("off"), plt.title("src1")
plt.imshow(src1, cmap="gray", vmin=0, vmax=255)
plt.subplot(232), plt.axis("off"), plt.title("src2")
plt.imshow(src2, cmap="gray", vmin=0, vmax=255)
plt.subplot(233), plt.axis("off"), plt.title("bitwise_and()")
plt.imshow(dst1, cmap="gray", vmin=0, vmax=255)
plt.subplot(234), plt.axis("off"), plt.title("bitwise_or()")
plt.imshow(dst2, cmap="gray", vmin=0, vmax=255)
plt.subplot(235), plt.axis("off"), plt.title("bitwise_xor()")
plt.imshow(dst3, cmap="gray", vmin=0, vmax=255)
plt.subplot(236), plt.axis("off"), plt.title("bitwise_not()")
plt.imshow(dst4, cmap="gray", vmin=0, vmax=255)
plt.show()
