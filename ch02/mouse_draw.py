import sys
import cv2

src = cv2.imread("cat.bmp")

if src is None:
    print("Image load failed!")
    sys.exit()

img = src.copy()

oldx, oldy = -1, -1

def on_mouse(event, x, y, flags, _):
    global oldx, oldy

    if event == cv2.EVENT_LBUTTONDOWN:
        oldx, oldy = x, y
        print(f"EVENT_LBUTTONDOWN: {x}, {y}")

    elif event == cv2.EVENT_LBUTTONUP:
        print(f"EVENT_LBUTTONUP: {x}, {y}")

    elif event == cv2.EVENT_MOUSEMOVE:
        if flags & cv2.EVENT_FLAG_LBUTTON:
            cv2.line(img, (oldx, oldy), (x, y), (0, 0, 255), 4, cv2.LINE_AA)
            cv2.imshow("img", img)
            oldx, oldy = x, y

cv2.imshow("img", img)
cv2.setMouseCallback("img", on_mouse)

while True:
    k = cv2.waitKey()

    if k == ord(" "):
        img = src.copy()
        cv2.imshow("img", img)
    elif k == 27:
        break

cv2.destroyAllWindows()
