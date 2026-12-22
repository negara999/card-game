"""Test the CVAT card-reader function locally, without Nuclio.

Run the exact code the serverless function runs on a still image or a video
frame, print the CVAT shapes, and optionally draw them / write a nuctl request.

    python ml/cvat/annotate.py frame.jpg
    python ml/cvat/annotate.py frame.jpg --draw /tmp/out.jpg
    python ml/cvat/annotate.py frame.jpg --request /tmp/input.json
    python ml/cvat/annotate.py clip.mp4 --at 2.4
"""
import argparse
import base64
import json
import os

import cv2

from model_handler import CardDetector

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "..", "..", "models", "cards_riffle.onnx")


def load_image(path, at=None):
    if at is None:
        img = cv2.imread(path)
        if img is None:
            raise SystemExit(f"cannot read image: {path}")
        return img
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    cap.set(cv2.CAP_PROP_POS_MSEC, at * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame at {at}s from {path}")
    return img


def draw(img, results):
    for r in results:
        x0, y0, x1, y1 = r["points"]
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
        text = f"{r['label']} {float(r['confidence']):.2f}"
        cv2.putText(img, text, (x0, max(12, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="image or video path")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--class-agnostic", action="store_true",
                    help="NMS across all labels instead of per label (single-pass only)")
    ap.add_argument("--single", action="store_true",
                    help="one model pass instead of the two-spot mosaic read")
    ap.add_argument("--at", type=float, help="seek this many seconds into a video")
    ap.add_argument("--draw", help="write an annotated image here")
    ap.add_argument("--request", help="write the exact nuctl request JSON here")
    args = ap.parse_args()

    img = load_image(args.input, args.at)
    det = CardDetector(args.model)
    if args.single:
        results = det.detect(img, conf=args.threshold, iou_thr=args.iou,
                             per_class=not args.class_agnostic)
    else:
        results = det.detect_mosaic(img, conf=args.threshold)

    print(json.dumps(results, indent=2))
    print(f"# {len(results)} card(s)", file=__import__("sys").stderr)

    if args.draw:
        cv2.imwrite(args.draw, draw(img.copy(), results))
        print(f"wrote {args.draw}", file=__import__("sys").stderr)

    if args.request:
        ok, buf = cv2.imencode(".jpg", img)
        payload = {"image": base64.b64encode(buf.tobytes()).decode("ascii"),
                   "threshold": args.threshold}
        with open(args.request, "w") as f:
            json.dump(payload, f)
        print(f"wrote {args.request}", file=__import__("sys").stderr)


if __name__ == "__main__":
    main()