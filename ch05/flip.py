import sys
import cv2

src = cv2.imread("eastsea.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

cv2.imshow("src", src)

for flipCode in (1, 0, -1):
    dst = cv2.flip(src, flipCode)

    desc = f"cv2.flip(src, {flipCode})"
    cv2.putText(dst, desc, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
        
    cv2.imshow("dst", dst)
    cv2.waitKey()

cv2.destroyAllWindows()
