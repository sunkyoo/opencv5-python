import os
import sys
import numpy as np
import cv2

# 한글 경로명 처리를 위한 cv2.imread() 래퍼 함수
def imread_kr(filename, flags=cv2.IMREAD_COLOR):
    try:
        data = np.fromfile(filename, np.uint8)
        img = cv2.imdecode(data, flags)
        return img
    except Exception as e:
        print(e)
        return None

# 한글 경로명 처리를 위한 cv2.imwrite() 래퍼 함수
def imwrite_kr(filename, img, params=None):
    try:
        ext = os.path.splitext(filename)[1]
        ret, data = cv2.imencode(ext, img, params)

        if ret:
            with open(filename, mode="wb") as f:
                data.tofile(f)
            return True
        else:
            return False
    except Exception as e:
        print(e)
        return False

img = imread_kr("고양이.bmp", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Image load failed!")
    sys.exit()

ret = imwrite_kr("회색 고양이.bmp", img)

if ret:
    print("Image save succeeded!")
else:
    print("Image save failed!")

cv2.namedWindow("image")
cv2.imshow("image", img)
cv2.waitKey()
cv2.destroyAllWindows()
