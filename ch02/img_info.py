import sys
import cv2

img1 = cv2.imread("cat.bmp", cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread("cat.bmp", cv2.IMREAD_COLOR)

if img1 is None or img2 is None:
    print("Image load failed!")
    sys.exit()

print("type(img1):", type(img1))
print("img1.ndim:", img1.ndim)
print("img1.shape:", img1.shape)
print("img1.size:", img1.size)
print("img1.dtype:", img1.dtype)
print("")

print("type(img2):", type(img2))
print("img2.ndim:", img2.ndim)
print("img2.shape:", img2.shape)
print("img2.size:", img2.size)
print("img2.dtype:", img2.dtype)
print("")

h1, w1 = img1.shape[:2]
print(f"img1 size: {w1} x {h1}")

h2, w2 = img2.shape[:2]
print(f"img2 size: {w2} x {h2}")

if img1.ndim == 2:
    print("img1 is a grayscale image.")
elif img1.ndim == 3:
    print("img1 is a color image.")

if len(img2.shape) == 2:
    print("img2 is a grayscale image.")
elif len(img2.shape) == 3:
    print("img2 is a color image.")