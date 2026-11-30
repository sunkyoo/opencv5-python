import sys
import cv2
from matplotlib import pyplot as plt

src1 = cv2.imread("cat.bmp", cv2.IMREAD_GRAYSCALE)
src2 = cv2.imread("whitebox.bmp", cv2.IMREAD_GRAYSCALE)

if src1 is None or src2 is None:
    print("Image load failed!")
    sys.exit()

dst1 = cv2.add(src1, src2)
dst2 = cv2.addWeighted(src1, 0.5, src2, 0.5, 0.0)
dst3 = cv2.subtract(src1, src2)
dst4 = cv2.absdiff(src1, src2)

plt.figure("Arithmetic_op", figsize=(12, 6))
plt.subplot(231), plt.axis("off"), plt.title("src1")
plt.imshow(src1, cmap="gray", vmin=0, vmax=255)
plt.subplot(232), plt.axis("off"), plt.title("src2")
plt.imshow(src2, cmap="gray", vmin=0, vmax=255)
plt.subplot(233), plt.axis("off"), plt.title("add()")
plt.imshow(dst1, cmap="gray", vmin=0, vmax=255)
plt.subplot(234), plt.axis("off"), plt.title("addWeighted()")
plt.imshow(dst2, cmap="gray", vmin=0, vmax=255)
plt.subplot(235), plt.axis("off"), plt.title("subtract()")
plt.imshow(dst3, cmap="gray", vmin=0, vmax=255)
plt.subplot(236), plt.axis("off"), plt.title("absdiff()")
plt.imshow(dst4, cmap="gray", vmin=0, vmax=255)
plt.show()
