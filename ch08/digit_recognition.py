import cv2

def load_digits():
    img_digits = []

    for i in range(10):
        filename = f"./digits/digit{i}.bmp"
        img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None

        img_digits.append(img)

    return img_digits

def find_digit(img, img_digits):
    resized_img = cv2.resize(img, (100, 150))
    max_idx = -1
    max_ccoeff = -1

    for i, templ in enumerate(img_digits):
        res = cv2.matchTemplate(resized_img, templ, cv2.TM_CCOEFF_NORMED)
        ccoeff = res[0, 0]

        if ccoeff > max_ccoeff:
            max_ccoeff = ccoeff
            max_idx = i

    return max_idx

def main():
    src = cv2.imread("digits_print.bmp")

    if src is None:
        print("Image load failed!")
        return

    img_digits = load_digits()  # list of ndarray

    if img_digits is None:
        print("Digit images load failed!")
        return

    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    _, bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    cnt, _, stats, _ = cv2.connectedComponentsWithStats(bin)

    dst = src.copy()
    for i in range(1, cnt):
        x, y, w, h, s = stats[i]

        if s < 1000:
            continue

        digit = find_digit(gray[y:y+h, x:x+w], img_digits)
        cv2.rectangle(dst, (x, y, w, h), (0, 255, 255), 2)
        cv2.putText(dst, str(digit), (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 255))

    cv2.imshow("dst", dst)
    cv2.waitKey()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
