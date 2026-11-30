import sys
import numpy as np
import cv2

def draw_flow(img, flow, step=16):
    h, w = img.shape[:2]
    disp = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    for y in range(0, h, step):
        for x in range(0, w, step):
            mx, my = flow[y, x]
            end_point = (int(x + mx), int(y + my))
            
            cv2.arrowedLine(disp, (x, y), end_point, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(disp, (x, y), 1, (0, 128, 255), -1, cv2.LINE_AA)

    return disp

def draw_hsv(flow):
    h, w = flow.shape[:2]
    fx, fy = flow[:, :, 0], flow[:, :, 1]
    ang = np.arctan2(fy, fx) + np.pi
    v = np.sqrt(fx*fx + fy*fy)

    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[:, :, 0] = ang*(180 / np.pi / 2)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = np.minimum(v*20, 255)

    disp = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return disp

cap = cv2.VideoCapture("vtest.avi")

if not cap.isOpened():
    print("Video open failed!")
    sys.exit()

_, frame = cap.read()
gray1 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

dis = cv2.DISOpticalFlow.create()

pos = 1
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray2 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    flow = dis.calc(gray1, gray2, None)

    cv2.putText(frame, f"Frame: {pos}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
    pos += 1

    cv2.imshow("frame", frame)
    cv2.imshow("flow", draw_flow(gray2, flow))
    cv2.imshow("hsv", draw_hsv(flow))
    if cv2.waitKey(20) == 27:
        break

    gray1 = gray2

cap.release()
cv2.destroyAllWindows()
