"""Fine-tune the riffle detector on newly labelled video frames (much faster than train.py).

    ml/riffle/.venv/bin/python ml/riffle/finetune.py --clips 14,15 --name cards_riffle_ft

Starts from out/run/weights/best.pt (the model behind models/cards_riffle.onnx) and trains on
data/real (old clips) + data/new/<clip>_*.jpg (frames labelled from data/new/truth_ranges.json,
shown twice so they weigh more) + a smaller synthetic set. Exports out/<name>.onnx.
Leave a clip out of --clips to score the result honestly on it (score_videos.py)."""
import argparse
import glob
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', default='14,15', help='which data/new clips to train on')
    ap.add_argument('--name', default='cards_riffle_ft')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--images', type=int, default=1500, help='synthetic images')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--base', default=os.path.join(OUT, 'run', 'weights', 'best.pt'))
    args = ap.parse_args()

    sys.path.insert(0, HERE)
    import torch
    from ultralytics import YOLO, settings
    import compose
    settings.update({'sync': False})
    device = 0 if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    workers = max(1, (os.cpu_count() or 2) - 2)
    data = os.path.join(HERE, 'dataset_' + args.name)
    print(f'device={device}  building {args.images} synthetic images...', flush=True)
    compose.build(data, args.images, workers)
    n = 0
    for clip in args.clips.split(','):
        for f in glob.glob(os.path.join(HERE, 'data', 'new', clip + '_*.jpg')):
            stem = os.path.splitext(os.path.basename(f))[0]
            for copy in ('a', 'b'):
                shutil.copy(f, f'{data}/images/train/{stem}{copy}.jpg')
                shutil.copy(f[:-4] + '.txt', f'{data}/labels/train/{stem}{copy}.txt')
            n += 1
    print(f'added {n} labelled frames from clips {args.clips} (x2)', flush=True)

    os.makedirs(OUT, exist_ok=True)
    model = YOLO(args.base)
    # fliplr/flipud must stay 0: mirrored cards do not exist
    model.train(data=data + '/data.yaml', epochs=args.epochs, imgsz=640, batch=args.batch, device=device,
                workers=min(6, workers), project=OUT, name=args.name, exist_ok=True, patience=0, plots=False,
                lr0=.002, lrf=.2, warmup_epochs=1, fliplr=0, flipud=0, mosaic=.2, close_mosaic=3,
                degrees=20, translate=.1, scale=.3, shear=3, hsv_h=.01, hsv_s=.4, hsv_v=.5, erasing=0)
    exported = YOLO(str(model.trainer.best)).export(format='onnx', imgsz=640, opset=12)
    final = os.path.join(OUT, args.name + '.onnx')
    shutil.copy(exported, final)
    shutil.rmtree(data, ignore_errors=True)
    print('\nSaved', final)


if __name__ == '__main__':             # required: dataset workers re-import this file
    main()
