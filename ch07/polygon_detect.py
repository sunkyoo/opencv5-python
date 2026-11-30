import numpy as np
import cv2

def setLabel(img, pts, label):
    (x, y, w, h) = cv2.boundingRect(pts)
    cv2.rectangle(img, (x, y, w, h), (0, 0, 255), 1)
    cv2.putText(img, label, (x, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255))

def main():
    img = cv2.imread("polygon.bmp", cv2.IMREAD_COLOR)

    if img is None:
        print("Image load failed!")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, img_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(img_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    for pts in contours:
        if cv2.contourArea(pts) < 400:
            continue

        approx = cv2.approxPolyDP(pts, cv2.arcLength(pts, True)*0.02, True)
        vtc = len(approx)

        if vtc == 3:
            setLabel(img, pts, "TRI")
        elif vtc == 4:
            setLabel(img, pts, "QUAD")
        else:
            length = cv2.arcLength(pts, True)
            area = cv2.contourArea(pts)
            ratio = 4. * np.pi * area / (length * length)

            if ratio > 0.8:
                setLabel(img, pts, "CIR")

    cv2.imshow("img", img)
    cv2.waitKey()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
