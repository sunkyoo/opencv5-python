import sys
import cv2
import numpy as np

img = cv2.imread("game_play.png")
templ = cv2.imread("game_item.png")

if img is None or templ is None:
    print("Image load failed!")
    sys.exit()

res = cv2.matchTemplate(img, templ, cv2.TM_CCOEFF_NORMED)
res_norm = cv2.normalize(res, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

local_max = (res >= 0.7).astype(np.uint8) * 255
cnt, labels = cv2.connectedComponents(local_max)

for i in range(1, cnt):
    mask = (labels == i).astype(np.uint8)
    _, maxVal, _, maxLoc = cv2.minMaxLoc(res, mask)

    rc = (maxLoc[0], maxLoc[1], templ.shape[1], templ.shape[0])
    cv2.rectangle(img, rc, (0, 255, 255), 2)
    cv2.putText(img, str(round(maxVal, 3)), (rc[0], rc[1] - 4), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255))

cv2.imshow("img", img)
#cv2.imshow("res_norm", res_norm)
cv2.imshow("local_max", local_max)
cv2.waitKey()
cv2.destroyAllWindows()
