import sys
import cv2
import matplotlib.pyplot as plt

src = cv2.imread("cameraman.bmp", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image load failed!")
    sys.exit()

hist = cv2.calcHist([src], [0], None, [256], [0, 256])
print(hist.shape)
print(hist.dtype)

if hist.ndim == 2:
    hist = hist.ravel()

plt.figure("Image")
plt.axis("off")
plt.imshow(src, cmap="gray", vmin=0, vmax=255)

plt.figure("Histogram1", figsize=(5, 3))
plt.bar(range(256), hist, color="gray", width=1)

plt.figure("Histogram2", figsize=(5, 3))
plt.hist(src.ravel(), bins=256, range=[0, 256], color="gray")

plt.show()
