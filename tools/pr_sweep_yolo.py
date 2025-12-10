
import os, glob, argparse, json
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
import cv2
from yolo_gt_utils import read_yolo_txt_to_xyxy, box_iou_matrix

# 在 validation 上跑一次低門檻預測，再離線掃描 conf → PR/F1，選最佳 conf

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--iou', type=float, default=0.5)
    ap.add_argument('--conf_min', type=float, default=0.001)
    ap.add_argument('--conf_max', type=float, default=0.9)
    ap.add_argument('--conf_step', type=float, default=0.01)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    img_paths = sorted(glob.glob(os.path.join(args.images, '*')))

    # 一次性低門檻推論
    model = YOLO(args.model)
    results = model.predict(source=img_paths, conf=args.conf_min, iou=args.iou, save=False, stream=False, verbose=True)

    # 準備 GT 與 Pred（每張圖）
    all_gt = []   # list of (boxes)
    all_pred = [] # list of (boxes, scores)

    for p, r in zip(img_paths, results):
        img = cv2.imread(p)
        h, w = img.shape[:2]
        base = os.path.splitext(os.path.basename(p))[0]
        gt_path = os.path.join(args.labels, base + '.txt')
        gt_boxes, _ = read_yolo_txt_to_xyxy(gt_path, w, h)
        all_gt.append(gt_boxes)

        b = r.boxes
        if b is None or len(b) == 0:
            all_pred.append((np.zeros((0,4), dtype=np.float32), np.zeros((0,), dtype=np.float32)))
        else:
            xyxy = b.xyxy.cpu().numpy().astype(np.float32)
            conf = b.conf.cpu().numpy().astype(np.float32)
            all_pred.append((xyxy, conf))

    # 掃描門檻
    confs = np.arange(args.conf_min, args.conf_max + 1e-9, args.conf_step)
    prs = []
    best = {"f1": -1, "conf": 0.25, "p": 0.0, "r": 0.0}

    for th in confs:
        TP = 0; FP = 0; FN = 0
        for (gt), (pred, scores) in zip(all_gt, all_pred):
            keep = scores >= th
            pred = pred[keep]
            if len(gt) == 0 and len(pred) == 0:
                continue
            if len(gt) == 0 and len(pred) > 0:
                FP += len(pred)
                continue
            if len(gt) > 0 and len(pred) == 0:
                FN += len(gt)
                continue
            ious = box_iou_matrix(pred, gt)
            matched_gt = set()
            for i in range(len(pred)):
                j = np.argmax(ious[i])
                if ious[i, j] >= args.iou and j not in matched_gt:
                    TP += 1
                    matched_gt.add(j)
                else:
                    FP += 1
            FN += (len(gt) - len(matched_gt))
        P = TP / max(1, (TP + FP))
        R = TP / max(1, (TP + FN))
        F1 = 2*P*R / max(1e-6, (P+R))
        prs.append((R, P))
        if F1 > best["f1"]:
            best = {"f1": float(F1), "conf": float(th), "p": float(P), "r": float(R)}

    # 畫 PR 曲線
    R = [x[0] for x in prs]
    P = [x[1] for x in prs]
    plt.figure()
    plt.plot(R, P)
    plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('PR (IoU={})'.format(args.iou))
    plt.grid(True)
    out_png = os.path.join(args.out, 'pr_curve.png')
    plt.savefig(out_png, dpi=200)

    # 保存最佳門檻
    with open(os.path.join(args.out, 'best_thresh.txt'), 'w') as f:
        f.write(str(best['conf']))
    with open(os.path.join(args.out, 'pr_summary.json'), 'w') as f:
        json.dump(best, f, indent=2)

    print('Best:', best)
    print('Saved:', out_png)