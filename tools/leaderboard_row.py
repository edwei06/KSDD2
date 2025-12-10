import argparse, pandas as pd, json, os

# 從 Ultralytics 的 results.csv 與我們的 fp_rate.json 產生 Leaderboard 一行

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_csv', required=True)
    ap.add_argument('--fp_rate_json', required=True)
    ap.add_argument('--model_name', required=True)
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--out_json', required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.results_csv)
    last = df.iloc[-1]
    with open(args.fp_rate_json, 'r') as f:
        fp = json.load(f)

    row = {
        'Model': args.model_name,
        'Input': getattr(last, 'imgsz', 'N/A') if 'imgsz' in df.columns else 'N/A',
        'mAP@0.5': float(last.get('metrics/mAP50', last.get('metrics/mAP50(B)', 0.0)) if hasattr(last, 'get') else last['metrics/mAP50']),
        'mAP@0.5:0.95': float(last.get('metrics/mAP50-95', 0.0) if hasattr(last, 'get') else last['metrics/mAP50-95']),
        'Recall': float(last.get('metrics/recall', 0.0) if hasattr(last, 'get') else last['metrics/recall']),
        'FP rate (Normal)': float(fp['fp_rate']),
        'Best Thresh': float(fp['conf'])
    }

    # 追加到 CSV
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    if not os.path.exists(args.out_csv):
        pd.DataFrame([row]).to_csv(args.out_csv, index=False)
    else:
        cur = pd.read_csv(args.out_csv)
        cur = pd.concat([cur, pd.DataFrame([row])], ignore_index=True)
        cur.to_csv(args.out_csv, index=False)

    with open(args.out_json, 'w') as f:
        json.dump(row, f, indent=2)

    print('Saved row to:', args.out_csv, args.out_json)
