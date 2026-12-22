"""Run cards_riffle.onnx with onnxruntime and return CVAT rectangles.

cards_riffle.onnx is a YOLO detector exported to ONNX with the raw output
[1, 4 + 52, N] (four box coordinates plus one score per card, no objectness and
no NMS). This decodes it the way localdetect.js and ultralytics do, so CVAT's
auto-annotation receives one rectangle around each card index, labelled with the
card name (AS, KH, 10D, ...).

Pure onnxruntime + OpenCV, so it deploys inside a Nuclio function without
Ultralytics or PyTorch.
"""
import ast

import cv2
import numpy as np
import onnxruntime as ort

RANKS = "A 2 3 4 5 6 7 8 9 10 J Q K".split()
SUITS = list("SHCD")
NAMES = [r + s for r in RANKS for s in SUITS]   # matches the model's class ids

TARGET = 140   # index long side (px) the detector reads best (see reader.py)
TILE = 320     # each spot is cropped tight into a TILE square; two fit in one 640 pass


def letterbox(im, size=640, color=(114, 114, 114)):
    """Resize keeping aspect ratio and pad to a size x size square (top-left fill)."""
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    canvas = np.full((size, size, 3), color, np.uint8)
    left, top = (size - nw) // 2, (size - nh) // 2
    if (nw, nh) != (w, h):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas[top:top + nh, left:left + nw] = im
    return canvas, r, left, top


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (area + 1e-6)


def nms(dets, thr=0.45, per_class=True):
    dets = sorted(dets, key=lambda d: d["score"], reverse=True)
    keep = []
    for d in dets:
        if all((per_class and k["label"] != d["label"]) or iou(d["points"], k["points"]) < thr
               for k in keep):
            keep.append(d)
    return keep


class CardDetector:
    def __init__(self, model_path, names=None):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        if ort.get_device() == "GPU":
            providers = ["CUDAExecutionProvider"] + providers
        self.session = ort.InferenceSession(model_path, providers=providers, sess_options=so)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        dims = self.session.get_inputs()[0].shape
        self.size = dims[2] if len(dims) > 2 and isinstance(dims[2], int) and dims[2] > 0 else 640
        self.names = names or self._names_from_metadata() or NAMES

    def _names_from_metadata(self):
        """The Ultralytics export stores {0: 'AS', 1: 'AH', ...} in model metadata."""
        try:
            meta = self.session.get_modelmeta().custom_metadata_map
            names = ast.literal_eval(meta["names"])
            return [names[i] for i in range(len(names))]
        except Exception:
            return None

    def _decode(self, out, conf, scale, left, top, w, h, iou_thr, per_class, undo=1.0):
        pred = out[0]
        if pred.shape[0] < pred.shape[1]:   # [4+nc, N] -> [N, 4+nc]
            pred = pred.T
        boxes, scores = pred[:, :4], pred[:, 4:]
        cls = scores.argmax(axis=1)
        confs = scores[np.arange(len(cls)), cls]
        m = confs >= conf
        boxes, cls, confs = boxes[m], cls[m], confs[m]

        dets = []
        for (cx, cy, bw, bh), c, s in zip(boxes, cls, confs):
            x0 = (cx - bw / 2 - left) / scale
            y0 = (cy - bh / 2 - top) / scale
            x1 = (cx + bw / 2 - left) / scale
            y1 = (cy + bh / 2 - top) / scale
            xtl, ytl = int(max(0, min(x0, w))), int(max(0, min(y0, h)))
            xbr, ybr = int(max(0, min(x1, w))), int(max(0, min(y1, h)))
            if xbr <= xtl or ybr <= ytl:
                continue
            # undo the read-width downscale so points are in original-image coords
            pts = [int(round(v / undo)) for v in (xtl, ytl, xbr, ybr)]
            dets.append({
                "score": float(s),
                "label": self.names[int(c)] if int(c) < len(self.names) else str(int(c)),
                "points": pts,
            })
        return nms(dets, iou_thr, per_class)

    def _raw(self, bgr, conf=0.02, iou_thr=0.45, per_class=True):
        """One model pass; boxes are in bgr's own pixel coordinates."""
        h, w = bgr.shape[:2]
        lb, scale, left, top = letterbox(bgr, self.size)
        x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        x = np.ascontiguousarray(x)
        out = self.session.run([self.output_name], {self.input_name: x})[0]
        return self._decode(out, conf, scale, left, top, w, h, iou_thr, per_class)

    @staticmethod
    def _to_cvat(dets):
        return [{"confidence": str(round(d["score"], 6)), "label": d["label"],
                 "points": d["points"], "type": "rectangle"} for d in dets]

    @staticmethod
    def _shrink(bgr, read_width):
        h, w = bgr.shape[:2]
        z = min(1.0, read_width / w)
        if z < 1.0:
            bgr = cv2.resize(bgr, (max(1, round(w * z)), max(1, round(h * z))),
                             interpolation=cv2.INTER_AREA)
        return bgr, z

    def detect(self, bgr, conf=0.15, iou_thr=0.45, per_class=True, read_width=960):
        """Single-pass detect on a frame downscaled to read_width (CVAT shapes)."""
        im, z = self._shrink(bgr, read_width)
        dets = self._raw(im, conf, iou_thr, per_class)
        for d in dets:
            d["points"] = [int(round(p / z)) for p in d["points"]]
        return self._to_cvat(dets)

    def detect_mosaic(self, bgr, conf=0.15, read_width=960):
        """Two-spot mosaic read, the same trick as localdetect.js / reader.py.

        Find the two likeliest index spots in the (downscaled) frame, crop each
        tight, resize the index to TARGET px, then read both again in one pass.
        This is what makes tilted/close-up cards (e.g. videos/14.mp4) readable
        when a single pass on the full frame fails.
        """
        H, W = bgr.shape[:2]
        im, z = self._shrink(bgr, read_width)
        cands = sorted(self._raw(im, 0.02), key=lambda d: -d["score"])
        iw = im.shape[1]
        spots = []
        for d in cands:
            x0, y0, x1, y1 = d["points"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if len(spots) < 2 and all(abs(cx - p["x"]) > iw / 24 or abs(cy - p["y"]) > iw / 24
                                      for p in spots):
                spots.append({"x": cx, "y": cy, "size": max(x1 - x0, y1 - y0)})

        if not spots:   # nothing to zoom into: fall back to a plain pass
            dets = self._raw(im, conf)
            for d in dets:
                d["points"] = [int(round(p / z)) for p in d["points"]]
            return self._to_cvat(dets)

        mosaic = np.full((2 * TILE, 2 * TILE, 3), 114, np.uint8)
        meta = []
        for k, s in enumerate(spots):
            side = max(8, int(TILE * s["size"] / TARGET))
            pad = cv2.copyMakeBorder(im, side, side, side, side, cv2.BORDER_CONSTANT,
                                     value=(114, 114, 114))
            cx0, cy0 = int(s["x"]) + side // 2, int(s["y"]) + side // 2
            mosaic[:TILE, k * TILE:(k + 1) * TILE] = cv2.resize(
                pad[cy0:cy0 + side, cx0:cx0 + side], (TILE, TILE))
            meta.append({"cx0": cx0, "cy0": cy0, "side": side})

        best = {}
        for d in self._raw(mosaic, 0.02):
            x0, y0, x1, y1 = d["points"]
            tile = 0 if (x0 + x1) / 2 < TILE else 1
            if tile < len(spots) and d["score"] > best.get(tile, {"score": -1})["score"]:
                best[tile] = d

        results = []
        for tile, d in best.items():
            if d["score"] < conf:
                continue
            m = meta[tile]
            s = m["side"] / TILE
            x0, y0, x1, y1 = d["points"]
            lx0, lx1 = x0 - tile * TILE, x1 - tile * TILE
            pts = [
                int(round((m["cx0"] + lx0 * s - m["side"]) / z)),
                int(round((m["cy0"] + y0 * s - m["side"]) / z)),
                int(round((m["cx0"] + lx1 * s - m["side"]) / z)),
                int(round((m["cy0"] + y1 * s - m["side"]) / z)),
            ]
            pts[0], pts[1] = max(0, min(pts[0], W)), max(0, min(pts[1], H))
            pts[2], pts[3] = max(0, min(pts[2], W)), max(0, min(pts[3], H))
            if pts[2] <= pts[0] or pts[3] <= pts[1]:
                continue
            results.append({"score": d["score"], "label": d["label"], "points": pts})

        # a deck has no repeats: keep the strongest read per card
        uniq = {}
        for r in results:
            if r["label"] not in uniq or r["score"] > uniq[r["label"]]["score"]:
                uniq[r["label"]] = r
        return self._to_cvat(sorted(uniq.values(), key=lambda d: -d["score"]))

    def infer(self, image, threshold=0.15, mosaic=True):
        """PIL image (RGB) -> CVAT rectangles."""
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        return self.detect_mosaic(bgr, conf=threshold) if mosaic else self.detect(bgr, conf=threshold)