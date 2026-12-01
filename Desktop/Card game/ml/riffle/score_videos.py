"""Score the riffle reader on whole videos against data/video_truth.json.

    python3 ml/riffle/score_videos.py [model.onnx] [videos folder]

Reads every frame (like the app's eachFrame), decodes the card order and prints
precision (decoded cards that are right and in order) and recall per video.
Run it with the training venv: ml/riffle/.venv/bin/python (created by train.py)."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, '..', '..')


def lcs(a, b):
    L = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            L[i + 1][j + 1] = L[i][j] + 1 if x == y else max(L[i][j + 1], L[i + 1][j])
    return L[-1][-1]


def main():
    import cv2
    from ultralytics import YOLO
    from reader import decode, read_scores
    onnx = sys.argv[1] if len(sys.argv) > 1 else os.path.join(APP, 'models', 'cards_riffle.onnx')
    folder = sys.argv[2] if len(sys.argv) > 2 else os.path.join(APP, 'videos')
    truth = json.load(open(os.path.join(HERE, 'data', 'video_truth.json')))
    model = YOLO(onnx, task='detect')
    right = out = total = 0
    for path in sorted(glob.glob(os.path.join(folder, '*.mp4'))):
        name = os.path.basename(path)
        if name not in truth:
            print(f'{name}: no truth, skipped')
            continue
        cap, frames = cv2.VideoCapture(path), []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            frames.append(read_scores(model, im))
        got, want = decode(frames), truth[name]
        m = lcs(got, want)
        right, out, total = right + m, out + len(got), total + len(want)
        print(f'{name}: {m}/{len(got)} right (precision {m / max(1, len(got)):.1%}), '
              f'{m}/{len(want)} found (recall {m / len(want):.1%})'
              + (f'  wrong: {[c for c in got if c not in want]}  missed: {[c for c in want if c not in got]}'
                 if m < max(len(got), len(want)) else ''), flush=True)
    print(f'TOTAL precision {right / max(1, out):.2%}  recall {right / max(1, total):.2%}')


if __name__ == '__main__':
    main()
