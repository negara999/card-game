# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

A static, no-build web app for tracking/dealing **Texas Hold'em**: a 52-card
deck you click to assign to player label slots, the board (Blank Cards), split
cards, and a numbered Custom Table. Winners are evaluated with real Hold'em
hand ranking (`computeWinners` in `main.js`).

## Running

Open `index.html` directly (`file://` works) or serve the folder statically.
Deployed on Vercel with HTTP Basic auth (`middleware.js`) and no-cache headers.

## Files

- `index.html` — shell + header controls
- `main.js` — deck, slots, custom table, undo/redo, `computeWinners`
- `scanner.js` — in-browser camera scanner (Roboflow inferencejs)
- `assist.js` — "tap cards in deal order" assistant
- `localdetect.js` — offline video reader (onnxruntime-web + `models/cards_real.onnx`)
- `style.css`, `assist.css` — styling
- `ml/` — Python training/eval scripts (not needed at runtime)
- `models/` — exported ONNX models (`cards_real.onnx`, `cards_yolo.onnx`, `cardnet.onnx`)

## Local detection (`localdetect.js`)

The web app can read a deal video entirely in the browser with the local models:

```js
await LocalDetect.load();                 // loads the bundled ensemble
const { sequence } = await LocalDetect.readVideo('/video.mp4'); // [AS, KC, ...]
```

There is also a **Local Video** button in the header that opens a file picker.
The reader samples frames with `video.currentTime` seeks, runs two YOLO index
detectors (512×512), and collapses per-frame reads into the dealt order
(sliding majority + longest-run-per-card). Defaults: `fps=20, conf=0.08,
minVotes=4`. Video seeking needs an HTTP server that supports `Range` requests
(Vercel does; `python -m http.server` does **not**, so use the Node range server
or open via `file://`).

### Models & verified accuracy

- `models/cards_real_v3.onnx` — fine-tuned on the three demo clips (mild aug).
- `models/cards_real.onnx` — retrained with strong angle/zoom augmentation
  (`degrees=35, scale=0.5, shear=5, perspective, erasing`), 268 frames.
- `localdetect.js` runs both and prefers agreement, so the demo clips stay
  exact while new angles/zoom keep working. Verified in headless Chrome:

| Input | Exact order |
|---|---|
| `…-32.mp4` original | 14/14 |
| rotations ±25°, +35° | 14/14 |
| zoom 1.3× / 0.75× | 14/14 |
| `…-37.mp4` original | 6/6 |
| `…-20.mp4` original | 8/9 labelled (3 cards there were never labelled) |

- Retrain with `python ml/build_real_yolo.py --out /tmp/real_yolo` then
  `python ml/train_real_yolo.py --data /tmp/real_yolo/data.yaml`, export the
  best checkpoint to ONNX, and copy it to `models/cards_real.onnx`.
- `ml/_best.pt` is the CardNet rank+suit classifier, **not** a YOLO detector.
  `ml/read_yolo_winner.py` expects a YOLO model (`models/cards_yolo.onnx`) and
  fails with a clear message otherwise.
- **Riffle retraining (one command, any OS, Python 3.9+):** `python3 ml/riffle/train.py`
  sets up its own venv, builds the dataset from `ml/riffle/data`, trains, exports
  `ml/riffle/out/cards_riffle.onnx` and scores it on held-out videos. Options:
  `--epochs`, `--images`, `--batch` (lower if the GPU runs out of memory).
- **Riffle reading in the app:** the **Riffle Video** button (or
  `LocalDetect.load(LocalDetect.RIFFLE_MODELS)` then `readVideo(url, { riffle: true })`)
  uses `models/cards_riffle.onnx` (640 input; copy it from `ml/riffle/out/`).
  `mosaicRead` finds the two likeliest index spots in the full frame, then reads
  both again in one pass, each cropped tight and resized so the index is ~140 px
  (the detector is sensitive to index size in both directions). `decodeRiffle`
  groups frames into card events, assigns every event a different card (a deck
  has no repeats), then adds cards glimpsed in a single frame that no event
  claimed. `ml/riffle/reader.py` is the same logic in Python and is what
  `train.py` scores with; keep the two in sync. `eachFrame` visits every real
  frame once (half-frame seeks, repeats dropped) because a riffled card can
  live in one frame; two detections per frame, about 0.7 s per frame in wasm.
  The Scan dialog's Video upload (`scanner.js`) uses this reader too.
- Limit: a card that falls stuck to its neighbour shows in no frame at 60 fps
  and cannot be read; record slower riffles or at 120/240 fps.
- Older `models/cards_yolo.onnx` does not generalise to the example videos;
  `cardnet.onnx` is synthetic-only (~97% synthetic, poor on real video).

The in-browser Roboflow scanner (`scanner.js`) and tap-to-deal assistant
(`assist.js`) remain the zero-training paths.
