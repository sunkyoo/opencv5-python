import cv2

img1 = cv2.imread("cat.bmp")

img2 = img1[100:350, 250:500]
img3 = img1[100:350, 250:500].copy()

img2[:] = ~img2[:]

cv2.imshow("img1", img1)
cv2.imshow("img2", img2)
cv2.imshow("img3", img3)
cv2.waitKey()
cv2.destroyAllWindows()
