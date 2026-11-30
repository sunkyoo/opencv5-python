import cv2

# Pixel access for a grayscale image 
img1 = cv2.imread("digit5.bmp", cv2.IMREAD_GRAYSCALE)
print(img1)

print(f"img1[2, 4]: {img1[2, 4]}")
img1[2, 4] = 255
print(f"img1[2, 4]: {img1[2, 4]}")

img1 = cv2.imread("digit5.bmp", cv2.IMREAD_GRAYSCALE)
img1[5:8, 2:7] = 100
print(img1)

img1[:, :] = 255
img1[:] = 255
img1.fill(255)

# Pixel access for a color image 
img2 = cv2.imread("cat.bmp")

print(f"img2[0, 0]: {img2[0, 0]}")

b1 = img2[0, 0, 0]
g1 = img2[0, 0, 1]
r1 = img2[0, 0, 2]
print(f"b1, g1, r1: {b1}, {g1}, {r1}")

img2[0, 0] = (0, 0, 255)
print(f"img2[0, 0] = {img2[0, 0]}")

img2[:, :] = (0, 255, 255)  # img2[:] = (0, 255, 255)

cv2.imshow("img2", img2)
cv2.waitKey()
cv2.destroyAllWindows()
