import os, glob, random, shutil, argparse

# 從 root/train 中切 15% 到 root/val，保持有/無缺陷比例（以是否存在非空 txt 為準）

def non_empty_label(label_path):
    return os.path.exists(label_path) and os.path.getsize(label_path) > 0

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--ratio', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=2025)
    ap.add_argument('--move', type=int, default=1, help='1=move, 0=copy')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tr_img_dir = os.path.join(args.root, 'train', 'images')
    tr_lbl_dir = os.path.join(args.root, 'train', 'labels')
    tr_gt_dir  = os.path.join(args.root, 'train', 'ground_truth')

    va_img_dir = os.path.join(args.root, 'val', 'images')
    va_lbl_dir = os.path.join(args.root, 'val', 'labels')
    va_gt_dir  = os.path.join(args.root, 'val', 'ground_truth')

    for d in [va_img_dir, va_lbl_dir, va_gt_dir]:
        os.makedirs(d, exist_ok=True)

    imgs = sorted(glob.glob(os.path.join(tr_img_dir, '*')))
    pos, neg = [], []
    for p in imgs:
        b = os.path.splitext(os.path.basename(p))[0]
        lbl = os.path.join(tr_lbl_dir, b + '.txt')
        (pos if non_empty_label(lbl) else neg).append(b)

    def move_or_copy(baselist):
        k = max(1, int(len(baselist)*args.ratio))
        pick = set(rng.sample(baselist, k))
        for b in pick:
            # image
            for ext in ['', '.png', '.jpg', '.jpeg']:
                src = os.path.join(tr_img_dir, b + ext) if ext else next((p for p in glob.glob(os.path.join(tr_img_dir, b + '.*'))), None)
                if src and os.path.exists(src):
                    dst = os.path.join(va_img_dir, os.path.basename(src))
                    (shutil.move if args.move else shutil.copy2)(src, dst)
                    break
            # label
            lbl = os.path.join(tr_lbl_dir, b + '.txt')
            if os.path.exists(lbl):
                (shutil.move if args.move else shutil.copy2)(lbl, os.path.join(va_lbl_dir, b + '.txt'))
            # gt（可有可無）
            gt = os.path.join(tr_gt_dir, b + '_GT.png')
            if os.path.exists(gt):
                (shutil.move if args.move else shutil.copy2)(gt, os.path.join(va_gt_dir, b + '_GT.png'))

    move_or_copy(pos)
    move_or_copy(neg)
    print('val split done.')
