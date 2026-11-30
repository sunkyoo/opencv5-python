import numpy as np
import cv2

img = np.full((480, 640, 3), 255, dtype=np.uint8)

cv2.line(img, (50, 40), (200, 80), (0, 0, 255))
cv2.line(img, (50, 70), (200, 110), (0, 0, 128), 2, cv2.LINE_AA)

cv2.arrowedLine(img, (50, 100), (200, 140), (0, 128, 128))
cv2.arrowedLine(img, (50, 130), (200, 170), (0, 128, 255), 
                line_type=cv2.LINE_AA, tipLength=0.06)

cv2.rectangle(img, (250, 50, 150, 120), (0, 255, 0), 2)
cv2.rectangle(img, (270, 70), (380, 150), (0, 128, 0), -1)

cv2.circle(img, (520, 100), 60, (255, 0, 0), 3, cv2.LINE_AA)
cv2.circle(img, (520, 100), 30, (255, 255, 0), -1, cv2.LINE_AA)

cv2.ellipse(img, (120, 260), (60, 60), 0, 0, 270, (128, 192, 255), -1, cv2.LINE_AA)
cv2.ellipse(img, (320, 260), (80, 30), 135, 0, 360, (255, 0, 255), 2, cv2.LINE_AA)

pts = np.array([[450, 200], [580, 200], [500, 300], [450, 300]], dtype=np.int32)
cv2.fillPoly(img, [pts], (0, 255, 255), cv2.LINE_AA)
cv2.polylines(img, [pts + 20], True, (0, 128, 128), 2, cv2.LINE_AA)

text = "안녕? OpenCV " + cv2.__version__
cv2.putText(img, text, (50, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 128))
cv2.putText(img, text, (50, 420), (255, 0, 128), None, 22)

fface = cv2.FontFace("c:\\Windows\\Fonts\\batang.ttc")
cv2.putText(img, text, (50, 460), (128, 128, 0), fface, 22)

cv2.imshow("img", img)
cv2.waitKey()
cv2.destroyAllWindows()
