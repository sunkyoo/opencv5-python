import numpy as np
import cv2

src = np.array([[  0,   0, 255, 255,   0,   0,   0, 0],
                [255, 255, 255, 255,   0,   0, 255, 0],
                [255, 255, 255, 255,   0,   0,   0, 0],
                [  0,   0,   0,   0,   0,   0,   0, 0],
                [  0,   0,   0,   0, 255, 255, 255, 0],
                [  0,   0,   0, 255, 255, 255, 255, 0],
                [  0,   0, 255, 255,   0,   0, 255, 0],
                [  0,   0, 255, 255, 255, 255, 255, 0]], dtype=np.uint8)

cnt, labels = cv2.connectedComponents(src)

print("cnt:", cnt)
print("labels:", labels, sep="\n")

cnt, labels, stats, centroids = cv2.connectedComponentsWithStats(src)

print("cnt:", cnt)
print("labels:", labels, sep="\n")
print("stats:", stats, sep="\n")
print("centroids:", centroids, sep="\n")
