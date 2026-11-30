import sys
import cv2

cap1 = cv2.VideoCapture("video1.mp4")
cap2 = cv2.VideoCapture("video2.mp4")

if not cap1.isOpened() or not cap2.isOpened():
    print("video open failed!")
    sys.exit()

frame_cnt1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
frame_cnt2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap1.get(cv2.CAP_PROP_FPS)

print(f"frame_cnt1: {frame_cnt1}")
print(f"frame_cnt2: {frame_cnt2}")
print(f"frame size: {w}x{h}")
print(f"FPS: {fps:5.2f}")

effect_frames = int(fps * 2)  # For two seconds
delay = 10

file_out = "output.mp4"
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(file_out, fourcc, fps, (w, h))

if not out.isOpened():
    print("VideoWriter open failed!")
    cap1.release()
    cap2.release()
    sys.exit()

# Copy video #1
for i in range(frame_cnt1 - effect_frames):
    ret1, frame1 = cap1.read()

    if not ret1:
        print("frame read error!")
        sys.exit()

    out.write(frame1)
    cv2.imshow("output", frame1)
    cv2.waitKey(delay)

# Video transition effect (wipe)
for i in range(effect_frames):
    ret1, frame1 = cap1.read()
    ret2, frame2 = cap2.read()

    if not ret1 or not ret2:
        print("frame read error!")
        sys.exit()

    dx = round(w * (i + 1) / effect_frames)
    frame1[:, :dx] = frame2[:, :dx]

    out.write(frame1)
    cv2.imshow("output", frame1)
    cv2.waitKey(delay)

# Copy video #2
for i in range(frame_cnt2 - effect_frames):
    ret2, frame2 = cap2.read()

    if not ret2:
        print("frame read error!")
        sys.exit()

    out.write(frame2)
    cv2.imshow("output", frame2)
    cv2.waitKey(delay)

cap1.release()
cap2.release()
out.release()
print(f"'{file_out}' file is successfully saved!")

cv2.destroyAllWindows()
