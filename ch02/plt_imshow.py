import matplotlib.pyplot as plt
import cv2

# Color image display
imgBGR = cv2.imread("cat.bmp")
imgRGB = cv2.cvtColor(imgBGR, cv2.COLOR_BGR2RGB)

plt.figure("color")
plt.axis("off")
plt.imshow(imgRGB)
plt.show()

# Grayscale image display
imgGray = cv2.imread("cat.bmp", cv2.IMREAD_GRAYSCALE)

plt.figure("gray")
plt.axis("off")
plt.imshow(imgGray, cmap="gray", vmin=0, vmax=255)
plt.show()

# Multiple images display (subplot)
plt.figure("subplot", figsize=(12, 6))
plt.subplot(121), plt.axis("off"), plt.imshow(imgRGB)
plt.subplot(122), plt.axis("off"), plt.imshow(imgGray, cmap="gray", vmin=0, vmax=255)
plt.show()
