
import os, glob, argparse, json

# Normal 影像定義：test/label 下「沒有對應 txt 或 txt 為空」

def is_normal(base, test_label_dir):
    p = os.path.join(test_label_dir, base + '.txt')
    return (not os.path.exists(p)) or (os.path.getsize(p) == 0)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_labels', required=True, help='predict 後保存的 labels 目錄')
    ap.add_argument('--test_images', required=True)
    ap.add_argument('--test_labels', required=True)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    imgs = sorted(glob.glob(os.path.join(args.test_images, '*')))
    normal_bases = []
    for p in imgs:
        b = os.path.splitext(os.path.basename(p))[0]
        if is_normal(b, args.test_labels):
            normal_bases.append(b)

    fp = 0
    for b in normal_bases:
        pred_txt = os.path.join(args.pred_labels, b + '.txt')
        fired = False
        if os.path.exists(pred_txt):
            for line in open(pred_txt):
                parts = line.strip().split()
                if len(parts) >= 6:  # class cx cy w h conf
                    conf = float(parts[5])
                    if conf >= args.conf:
                        fired = True; break
        if fired:
            fp += 1

    rate = fp / max(1, len(normal_bases))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'normal_images': len(normal_bases), 'fp_images': fp, 'fp_rate': rate, 'conf': args.conf}, f, indent=2)
    print('Normal images:', len(normal_bases), 'FP images:', fp, 'FP rate:', rate)