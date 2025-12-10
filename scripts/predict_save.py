import argparse, os
from ultralytics import YOLO

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--conf', type=float, default=None)
    ap.add_argument('--conf_from', type=str, default=None)
    ap.add_argument('--iou', type=float, default=0.5)
    args = ap.parse_args()

    if args.conf is None and args.conf_from:
        with open(args.conf_from, 'r') as f:
            args.conf = float(f.read().strip())
    if args.conf is None:
        args.conf = 0.25

    os.makedirs(args.out, exist_ok=True)
    model = YOLO(args.model)
    model.predict(
        source=args.images,
        conf=args.conf,
        iou=args.iou,
        save=True,
        save_txt=True,
        project=args.out,
        name='pred',
        verbose=True
    )

    print('Predictions saved to:', os.path.join(args.out, 'pred'))
