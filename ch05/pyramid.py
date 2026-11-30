import sys
import cv2

src = cv2.imread("cat.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

rc = (250, 120, 200, 200)  # cat face rectangle

cpy = src.copy()
cv2.rectangle(cpy, rc, (0, 0, 255), 2)
cv2.imshow("cpy", cpy)
cv2.waitKey()

for i in range(1, 3):
    src = cv2.pyrDown(src)
    cpy = src.copy()
    cv2.rectangle(cpy, rc, (0, 0, 255), 2, shift=i)
    cv2.imshow("cpy", cpy)
    cv2.waitKey()

cv2.destroyAllWindows()
