import sys
import numpy as np
import cv2
from matplotlib import pyplot as plt

src = cv2.imread("rose.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

dst1 = src + 50
dst2 = np.clip(src.astype(np.int32) + 50, 0, 255).astype(np.uint8)
dst3 = cv2.add(src, 50)

plt.subplot(221), plt.axis("off"), plt.title("src")
plt.imshow(cv2.cvtColor(src, cv2.COLOR_BGR2RGB))
plt.subplot(222), plt.axis("off"), plt.title("dst1")
plt.imshow(cv2.cvtColor(dst1, cv2.COLOR_BGR2RGB))
plt.subplot(223), plt.axis("off"), plt.title("dst2")
plt.imshow(cv2.cvtColor(dst2, cv2.COLOR_BGR2RGB))
plt.subplot(224), plt.axis("off"), plt.title("dst3")
plt.imshow(cv2.cvtColor(dst3, cv2.COLOR_BGR2RGB))
plt.show()
