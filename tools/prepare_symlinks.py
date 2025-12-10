import os
import argparse


# 將 root/*/label -> root/*/labels 建立軟連結，方便 Ultralytics 自動尋找標註


def safe_symlink(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        return
    os.symlink(src, dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='root 資料夾')
    args = ap.parse_args()


    for split in ['train', 'val', 'test']:
        lbl = os.path.join(args.root, split, 'label')
        dst = os.path.join(args.root, split, 'labels')
        if os.path.isdir(lbl):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                safe_symlink(lbl, dst)
                print(f"linked {lbl} -> {dst}")
            except OSError as e:
                print(f"skip linking {lbl} -> {dst}: {e}")