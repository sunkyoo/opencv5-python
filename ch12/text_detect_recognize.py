import sys
import numpy as np
import cv2

# Model file: 
# https://drive.google.com/uc?export=download&id=19YWhArrNccaoSza0CfkXlA8im4-lAGsR
# https://drive.google.com/uc?export=download&id=12diBsVJrS9ZEl6BNUiRp9s0xPALBS7kt
# Alphabet file:
# https://drive.google.com/uc?export=download&id=1oKXxXKusquimp7XY1mFvj9nwLzldVgBR

td_model = "TextModels/DB_TD500_resnet50.onnx"
tr_model = "TextModels/crnn_cs.onnx"
td_scale = 1/255.0
td_size = (736, 736)
td_mean = (122.67891434, 116.66876762, 104.00698793)
tr_scale = 1/127.5
tr_size = (100, 32)
tr_mean = (127.5, 127.5, 127.5)

try:
    detector = cv2.dnn.TextDetectionModel_DB(td_model)
    recognizer = cv2.dnn.TextRecognitionModel(tr_model)
except cv2.error:
    print("Model file load failed!")
    sys.exit()

try:
    with open("TextModels/alphabet_94.txt", "rt") as f:
        vocabulary = f.read().strip().splitlines()
except FileNotFoundError:
    print("Alphabet file load failed!")
    sys.exit()

detector.setBinaryThreshold(0.3)
detector.setPolygonThreshold(0.5)
detector.setMaxCandidates(200)
detector.setUnclipRatio(2.0)
detector.setInputParams(scale=td_scale,
                        size=td_size,
                        mean=td_mean)

recognizer.setDecodeType("CTC-greedy")
recognizer.setVocabulary(vocabulary)
recognizer.setInputParams(scale=tr_scale,
                          size=tr_size,
                          mean=tr_mean)

def four_points_transform(frame, vertices):
    tw, th = tr_size
    target_vertices = np.float32([[2, th - 3], [2, 2],
                                  [tw - 3, 2], [tw - 3, th - 3]])

    pers = cv2.getPerspectiveTransform(vertices, target_vertices)
    res = cv2.warpPerspective(frame, pers, tr_size)
    return res

filenames = ["copy_centre.jpg", "road_closed.jpg", "patient.jpg", 
             "first_aid_kit.jpg"]

for filename in filenames:
    img = cv2.imread(filename)

    if img is None:
        print("Image load failed:", filename)
        continue

    detections, _ = detector.detect(img)

    if len(detections) > 0:
        img_cpy = img.copy()
        for quad in detections:
            cropped = four_points_transform(img_cpy, quad.astype(np.float32))
            recog_res = recognizer.recognize(cropped)

            cv2.polylines(img, [quad], True, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, recog_res, tuple(quad[3]), cv2.FONT_HERSHEY_SIMPLEX, 
                        1.0, (0, 0, 255))

    cv2.imshow("img", img)
    cv2.waitKey()

cv2.destroyAllWindows()
