import sys
import cv2

# Model files: 
# https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
# https://huggingface.co/opencv/face_recognition_sface

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

fd_model = "YuNet/face_detection_yunet_2026may.onnx"
fr_model = "SFace/face_recognition_sface_2021dec.onnx"

try:
    fd = cv2.FaceDetectorYN.create(fd_model, None, None, 0.8)
    fr = cv2.FaceRecognizerSF.create(fr_model, None)
except cv2.error:
    print("Model file load failed!")
    sys.exit()

ref_img = cv2.imread("Einstein.jpg")  # cv2.imread("Curie.jpg")

if ref_img is None:
    print("Reference image load failed")
    sys.exit()

fd.setInputSize((ref_img.shape[1], ref_img.shape[0]))
_, faces = fd.detect(ref_img)

if faces is None or faces.shape[0] != 1:
    print("The reference image must contain exactly one face!")
    sys.exit()

aligned_ref_img = fr.alignCrop(ref_img, faces[0])
ref_feature = fr.feature(aligned_ref_img)

img = cv2.imread("Solvay_conference_1927.jpg")

if img is None:
    print("Image load failed")
    sys.exit()

fd.setInputSize((img.shape[1], img.shape[0]))
_, faces = fd.detect(img)

if faces is not None:
    for face in faces:
        aligned_img = fr.alignCrop(img, face)
        feature = fr.feature(aligned_img)

        score = fr.match(ref_feature, feature, cv2.FaceRecognizerSF_FR_COSINE)

        if score > 0.5:  # Cosine similarity threshold
            color = (0, 255, 0)  # same person
        else:
            color = (0, 0, 255)  # diff person

        x, y, w, h = map(int, face[:4])
        cv2.rectangle(img, (x, y, w, h), color, 2)

        text = f"{score:4.2f}"
        cv2.putText(img, text, (x, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color)

cv2.imshow("ref_img", ref_img)
cv2.imshow("img", img)
cv2.waitKey()
cv2.destroyAllWindows()
