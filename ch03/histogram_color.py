import sys
import cv2
import matplotlib.pyplot as plt

src = cv2.imread("field.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

hist_b = cv2.calcHist([src], [0], None, [256], [0, 256])
hist_g = cv2.calcHist([src], [1], None, [256], [0, 256])
hist_r = cv2.calcHist([src], [2], None, [256], [0, 256])

plt.figure("Image")
plt.axis("off")
plt.imshow(cv2.cvtColor(src, cv2.COLOR_BGR2RGB))

plt.figure("Histogram", figsize=(5, 3))
plt.xticks([]), plt.yticks([])
plt.plot(hist_b, color="b")
plt.plot(hist_g, color="g")
plt.plot(hist_r, color="r")

plt.show()
