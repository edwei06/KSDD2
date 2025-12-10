import argparse
from ultralytics import YOLO

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='yolov8n.pt')
    ap.add_argument('--data', default='configs/data_ksdd2.yaml')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seed', type=int, default=2025)
    ap.add_argument('--name', required=True, help='run name under runs/detection')
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        seed=args.seed,
        project='runs/detection',
        name=args.name,
        verbose=True
    )

    # 一鍵驗證（會在 runs/detection/<name> 內產出 results.csv 等）
    model.val(project='runs/detection', name=args.name)
