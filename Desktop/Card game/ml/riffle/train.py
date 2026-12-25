"""Train the riffle card detector. One command, any OS, Python 3.9+:

    python3 "Desktop/Card game/ml/riffle/train.py"

Creates .venv, installs packages, builds the dataset, trains (CUDA / Apple GPU /
CPU, auto-detected), exports ONNX and scores it on videos it never trained on.
Result: ml/riffle/out/cards_riffle.onnx  (the app's models are not touched)
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import venv

HERE = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(HERE, '.venv')
OUT = os.path.join(HERE, 'out')


def scratch_dirs():
    """Move every temp/scratch write off C: (a full C: + its pagefile already
    killed several training runs with MemoryError / I/O-on-closed-file). Uses a
    folder on the same drive as this script, so a lone C: machine is unchanged."""
    drive = os.path.splitdrive(HERE)[0]   # '' on macOS / Linux: no drive letters there
    scratch = os.path.join(drive + os.sep, 'tmp-riffle') if drive else os.path.join(HERE, '.scratch')
    os.makedirs(scratch, exist_ok=True)
    os.environ['TMP'] = os.environ['TEMP'] = os.environ['TMPDIR'] = scratch
    os.environ['TORCH_HOME'] = os.path.join(scratch, 'torch')   # hub weights
    os.environ['HF_HOME'] = os.path.join(scratch, 'hf')         # HF cache
    return scratch


def bootstrap():
    """Re-run this script inside a private venv, creating it on first use."""
    if os.path.realpath(sys.prefix) == os.path.realpath(VENV):
        return
    py = os.path.join(VENV, *(('Scripts', 'python.exe') if os.name == 'nt' else ('bin', 'python')))
    done = os.path.join(VENV, '.installed')
    if not os.path.exists(done):
        print('Installing packages (first run only)...', flush=True)
        venv.create(VENV, with_pip=True, clear=True)
        pip = [py, '-m', 'pip', 'install', '-q']
        if os.name == 'nt' and shutil.which('nvidia-smi'):   # PyPI's Windows torch is CPU-only
            subprocess.check_call(pip + ['torch', 'torchvision', '--index-url',
                                         'https://download.pytorch.org/whl/cu126'])
        subprocess.check_call(pip + ['ultralytics', 'onnx', 'onnxslim', 'onnxruntime', 'matplotlib'])
        open(done, 'w').close()
    sys.exit(subprocess.call([py, os.path.abspath(__file__)] + sys.argv[1:]))


def score(onnx):
    """Held-out check. Clip 1 picks the best epoch; a/b/d are never trained on.
    right/wrong: best guess per frame. cards: the decoded order against the true order."""
    import cv2
    from ultralytics import YOLO
    from reader import decode, read_scores
    model = YOLO(onnx, task='detect')
    print('\nclip  frames  right  wrong  cards_read  extra_cards  false_hits_on_empty')
    for clip in '1abd':
        right = wrong = total = false = empty = 0
        frames, order = [], []
        for f in sorted(glob.glob(os.path.join(HERE, 'data', 'test', clip + '_*.jpg'))):
            truth = os.path.basename(f)[:-4].split('_')[2]
            s = read_scores(model, cv2.imread(f))
            frames.append(s)
            guess = max(s, key=s.get) if s and max(s.values()) >= .25 else None
            if truth == 'none':
                empty, false = empty + 1, false + (guess is not None)
                continue
            total, right, wrong = total + 1, right + (guess == truth), wrong + (guess not in (truth, None))
            if truth not in order:
                order.append(truth)
        got = decode(frames)
        L = [[0] * (len(order) + 1) for _ in range(len(got) + 1)]   # longest common subsequence
        for i, x in enumerate(got):
            for j, y in enumerate(order):
                L[i + 1][j + 1] = L[i][j] + 1 if x == y else max(L[i][j + 1], L[i + 1][j])
        read = L[-1][-1]
        print(f'{clip:4}  {total:6}  {right / total:5.0%}  {wrong / total:5.0%}  {read:>4}/{len(order):<5}  {len(got) - read:11}  {false}/{empty}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--images', type=int, default=6500)
    ap.add_argument('--batch', type=int, default=32, help='lower this if the GPU runs out of memory')
    ap.add_argument('--workers', type=int, default=0,
                    help='dataset build and DataLoader workers (default: cpu_count - 2, capped at 6); '
                         'lower this on a machine with little RAM')
    ap.add_argument('--resume', action='store_true',
                    help='continue the last interrupted run from its last.pt checkpoint instead of starting over')
    args = ap.parse_args()
    scratch = scratch_dirs()           # before bootstrap: child inherits TMP/TEMP
    bootstrap()

    import torch
    from ultralytics import YOLO, settings
    import compose
    # keep datasets/caches off C: too (settings.yaml lives in AppData; this only
    # redirects where ultralytics looks for/resolves datasets at runtime)
    settings.update({'sync': False, 'datasets_dir': scratch})   # no usage telemetry
    device = 0 if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    workers = args.workers or max(1, (os.cpu_count() or 2) - 2)

    data = os.path.join(HERE, 'dataset').replace('\\', '/')
    os.chdir(OUT)                      # base weights download lands here
    data_yaml = data + '/data.yaml'
    if args.resume:
        last = os.path.join(OUT, 'run', 'weights', 'last.pt')
        if not os.path.exists(last):
            print('No checkpoint to resume from:', last)
            sys.exit(1)
        model = YOLO(last)
        # resume=True keeps the run's own settings (epochs etc. come from args.yaml),
        # so --epochs is honoured only on a fresh run
        model.train(resume=True, device=device, batch=args.batch, workers=min(6, workers))
        exported = YOLO(str(model.trainer.best)).export(format='onnx', imgsz=640, opset=12)
        final = os.path.join(OUT, 'cards_riffle.onnx')
        shutil.copy(exported, final)
        score(final)
        print('\nSaved', final)
        return

    print(f'device={device}  building {args.images} images with {workers} workers...', flush=True)
    os.makedirs(OUT, exist_ok=True)
    compose.build(data, args.images, workers)
    model = YOLO('yolov8n.pt')
    # fliplr/flipud must stay 0: mirrored cards do not exist
    model.train(data=data_yaml, epochs=args.epochs, imgsz=640, batch=args.batch, device=device,
                workers=min(6, workers), project=OUT, name='run', exist_ok=True, patience=0, plots=False,
                fliplr=0, flipud=0, mosaic=.2, close_mosaic=min(6, args.epochs // 2), degrees=20, translate=.1,
                scale=.3, shear=3, hsv_h=.01, hsv_s=.4, hsv_v=.5, erasing=0)
    exported = YOLO(str(model.trainer.best)).export(format='onnx', imgsz=640, opset=12)
    final = os.path.join(OUT, 'cards_riffle.onnx')
    shutil.copy(exported, final)
    score(final)
    print('\nSaved', final)


if __name__ == '__main__':             # required: dataset workers re-import this file
    main()
