import sys
import numpy as np
import cv2

src = cv2.imread("cat.bmp")
logo = cv2.imread("opencv-logo-white.png", cv2.IMREAD_UNCHANGED)

if src is None or logo is None:
    print("Image load failed!")
    sys.exit()

h, w = src.shape[:2]
logo_h, logo_w = logo.shape[:2]

text = ">> 화살표 키를 눌러서 로고를 이동시킬 수 있습니다."
cv2.putText(src, text, (20, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255))

alpha = logo[:, :, 3:4].astype(np.float32) / 255.0
fore = logo[:, :, :3].astype(np.float32)

sx, sy = 30, 20
MOV = 10
while True:
    dst = src.copy()

    crop = dst[sy:sy + logo_h, sx:sx + logo_w]
    back = crop.astype(np.float32)

    blended = alpha * fore + (1.0 - alpha) * back
    crop[:] = np.round(blended).astype(np.uint8)

    cv2.imshow("dst", dst)

    key = cv2.waitKeyEx()

    if key == 0x250000 and sx >= MOV:                  # Left
        sx -= MOV
    elif key == 0x260000 and sy >= MOV:                # Up
        sy -= MOV
    elif key == 0x270000 and sx <= w - logo_w - MOV:   # Right
        sx += MOV
    elif key == 0x280000 and sy <= h - logo_h - MOV:   # Down
        sy += MOV
    elif key == 27:                                    # ESC
        break

cv2.destroyAllWindows()
