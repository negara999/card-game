"""train_real_yolo.py — fine-tune a YOLO card-index detector on real video.

Expects a dataset built by ml/build_real_yolo.py (data.yaml).  Card faces must
not be mirrored, so horizontal/vertical flips are disabled; rotation, scale,
translation and HSV jitter are used instead.

    python ml/train_real_yolo.py --data /tmp/real_yolo/data.yaml --epochs 50
"""
import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/tmp/real_yolo/data.yaml')
    ap.add_argument('--base', default='yolov8n.pt')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--imgsz', type=int, default=512)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--name', default='cards_real')
    ap.add_argument('--project', default='/tmp/card_runs')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()

    model = YOLO(args.base)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device='cpu',
        workers=2,
        project=args.project,
        name=args.name,
        exist_ok=True,
        resume=args.resume,
        patience=15,
        # cards must not be mirrored
        fliplr=0.0, flipud=0.0, mosaic=0.0,
        # strong geometric augmentation so new camera angles / zoom still work
        degrees=35.0, translate=0.15, scale=0.5, shear=5.0, perspective=0.0005,
        hsv_h=0.02, hsv_s=0.6, hsv_v=0.6, erasing=0.2,
        verbose=True,
    )


if __name__ == '__main__':
    main()
