import sys
import cv2

img = cv2.imread("circuit_mod.bmp", cv2.IMREAD_COLOR)
templ = cv2.imread("crystal.bmp", cv2.IMREAD_COLOR)

if img is None or templ is None:
    print("Image load failed!")
    sys.exit()

res = cv2.matchTemplate(img, templ, cv2.TM_CCOEFF_NORMED)
res_norm = cv2.normalize(res, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

_, maxVal, _, maxLoc = cv2.minMaxLoc(res)
print(f"maxVal: {maxVal:5.3f} / maxLoc: {maxLoc}")

th, tw = templ.shape[:2]
cv2.rectangle(img, maxLoc, (maxLoc[0] + tw, maxLoc[1] + th), (0, 0, 255), 2)

cv2.imshow("res_norm", res_norm)
cv2.imshow("img", img)
cv2.waitKey()
cv2.destroyAllWindows()
