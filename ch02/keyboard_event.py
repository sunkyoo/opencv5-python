import sys
import cv2

img = cv2.imread("cat.bmp", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Image load failed!")
    sys.exit()

cv2.namedWindow("image")
cv2.imshow("image", img)

while True:
    key = cv2.waitKey()

    if key == ord("i") or key == ord("I"):
        img = ~img
        cv2.imshow("image", img)
    elif key == 27 or key == ord("q") or key == ord("Q"):
        break

cv2.destroyAllWindows()
