import os, glob
import numpy as np
import cv2

# 讀 YOLO txt（cx, cy, w, h 為 [0,1]）並轉 xyxy（絕對像素）

def read_yolo_txt_to_xyxy(txt_path, img_w, img_h):
    boxes, cls = [], []
    if os.path.exists(txt_path):
        for line in open(txt_path):
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            c, xc, yc, w, h = map(float, parts[:5])
            bw, bh = w*img_w, h*img_h
            cx, cy = xc*img_w, yc*img_h
            x1, y1 = cx - bw/2, cy - bh/2
            x2, y2 = cx + bw/2, cy + bh/2
            boxes.append([x1,y1,x2,y2]); cls.append(int(c))
    return np.array(boxes, dtype=np.float32), np.array(cls, dtype=np.int32)

# IoU 計算

def box_iou_matrix(a, b):
    # a: (N,4), b: (M,4)
    N, M = len(a), len(b)
    ious = np.zeros((N, M), dtype=np.float32)
    for i in range(N):
        ax1, ay1, ax2, ay2 = a[i]
        aarea = max(0, ax2-ax1) * max(0, ay2-ay1)
        for j in range(M):
            bx1, by1, bx2, by2 = b[j]
            w = max(0, min(ax2,bx2) - max(ax1,bx1))
            h = max(0, min(ay2,by2) - max(ay1,by1))
            inter = w*h
            barea = max(0, bx2-bx1) * max(0, by2-by1)
            union = aarea + barea - inter + 1e-6
            ious[i,j] = inter/union
    return ious