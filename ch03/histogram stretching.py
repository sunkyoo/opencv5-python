import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt

src = cv2.imread("Hawkes.jpg", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

gmin = src.min()
gmax = src.max()

if gmax > gmin:
    dst = (src.astype(np.float32) - gmin) / (gmax - gmin) * 255
    dst = np.clip(np.round(dst), 0, 255).astype(np.uint8)
else:
    dst = np.zeros_like(src)

#dst = cv2.normalize(src, None, 0, 255, cv2.NORM_MINMAX)

plt.figure("src", figsize=(12, 4))
plt.subplot(121), plt.axis("off"), plt.imshow(src, cmap="gray", vmin=0, vmax=255)
plt.subplot(122), plt.hist(src.ravel(), bins=256, range=[0, 256], color="gray")

plt.figure("dst", figsize=(12, 4))
plt.subplot(121), plt.axis("off"), plt.imshow(dst, cmap="gray", vmin=0, vmax=255)
plt.subplot(122), plt.hist(dst.ravel(), bins=256, range=[0, 256], color="gray")

plt.show()
