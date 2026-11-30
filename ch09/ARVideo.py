import sys
import numpy as np
import cv2

DIST_RATIO = 0.7
NUM_GOOD_MATCHES = 50
INLIER_RATIO = 0.5
MIN_SCALE_RATIO = 0.1

# Reference image
img = cv2.imread("korea.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Image load failed!")
    sys.exit()

# Camera
cap1 = cv2.VideoCapture(0)

if not cap1.isOpened():
    print("Camera open failed!")
    sys.exit()

# Video
cap2 = cv2.VideoCapture("korea.mp4")

if not cap2.isOpened():
    print("Video load failed!")
    sys.exit()

# Initialization
img_h, img_w = img.shape[:2]
corners = np.float64([[0, 0, 1],
                      [0, img_h - 1, 1], 
                      [img_w - 1, img_h - 1, 1],
                      [img_w - 1, 0, 1]])

feature = cv2.SIFT.create()
kp1, desc1 = feature.detectAndCompute(img, None)

matcher = cv2.BFMatcher.create()

while True:
    ret1, frame1 = cap1.read()
    if not ret1:
        break

    gray = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    kp2, desc2 = feature.detectAndCompute(gray, None)

    matches = matcher.knnMatch(desc1, desc2, 2) if desc2 is not None else []

    good_matches = []
    for m in matches:
        if len(m) > 1 and m[0].distance < m[1].distance * DIST_RATIO:
            good_matches.append(m[0])

    if len(good_matches) > NUM_GOOD_MATCHES:
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

        H, inliers = cv2.findHomography(pts1, pts2, cv2.RANSAC)

        if H is not None and inliers is not None:
            num_inliers = cv2.countNonZero(inliers)
            inlier_ratio = num_inliers / len(good_matches)

            scales = (H @ corners.T)[2]
            same_side = np.all(scales > 0) or np.all(scales < 0)

            max_scale = np.max(np.abs(scales))
            min_scale = np.min(np.abs(scales))
            scale_ratio = min_scale / max_scale if max_scale > 0 else 0

            if (inlier_ratio > INLIER_RATIO and
                    same_side and
                    scale_ratio > MIN_SCALE_RATIO):
                ret2, frame2 = cap2.read()
                if not ret2:
                    cap2.set(cv2.CAP_PROP_POS_FRAMES, 0)

                    ret2, frame2 = cap2.read()
                    if not ret2:
                        break

                #frame2 = cv2.resize(frame2, (img_w, img_h))

                h, w = frame1.shape[:2]
                video_warp = cv2.warpPerspective(frame2, H, (w, h))

                white = np.full(frame2.shape[:2], 255, np.uint8)
                white_warp = cv2.warpPerspective(white, H, (w, h))

                cv2.copyTo(video_warp, white_warp, frame1)

    cv2.imshow("frame", frame1)
    if cv2.pollKey() == 27:
        break

cap1.release()
cap2.release()
cv2.destroyAllWindows()