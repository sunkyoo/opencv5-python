import sys
import cv2
import matplotlib.pyplot as plt

src = cv2.imread("Hawkes.jpg", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

dst = cv2.equalizeHist(src)

plt.figure("src", figsize=(12, 4))
plt.subplot(121), plt.axis("off"), plt.imshow(src, cmap="gray", vmin=0, vmax=255)
plt.subplot(122), plt.hist(src.ravel(), bins=256, range=[0, 256], color="gray")

plt.figure("dst", figsize=(12, 4))
plt.subplot(121), plt.axis("off"), plt.imshow(dst, cmap="gray", vmin=0, vmax=255)
plt.subplot(122), plt.hist(dst.ravel(), bins=256, range=[0, 256], color="gray")

plt.show()
