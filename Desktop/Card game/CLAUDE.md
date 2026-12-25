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
- `localdetect.js` — offline video reader (onnxruntime-web + `models/cards_real.onnx`)
- `style.css` — styling
- `ml/` — Python training/eval scripts (not needed at runtime)
- `ml/cvat/` — Nuclio function so CVAT auto-annotates card indexes with
  `cards_riffle.onnx`; `deploy.sh` installs it, `annotate.py` tests locally
- `models/` — exported ONNX models (`cards_real.onnx`, `cards_yolo.onnx`, `cardnet.onnx`)

## Local detection (`localdetect.js`)

The web app can read a deal video entirely in the browser with the local models:

```js
await LocalDetect.load();                 // loads the bundled ensemble
const { sequence } = await LocalDetect.readVideo('/video.mp4'); // [AS, KC, ...]
```

The header's **Riffle Video** button reads a picked file with the riffle model;
**Video** (in `scanner.js`) does the same and then deals the cards and shows the winner.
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
  claimed. Three guards stop blurred frames from naming wrong cards (they were the
  only source of wrong cards): a glimpse must be its frame's top read (a runner-up
  is mostly a 6/9-style shadow); a glimpse is skipped when the frame also reads
  another suit of the same rank (two same-rank cards blurring past each other);
  a weak frame (< `SURE` = 0.5) sandwiched between two frames of the same other
  card is that card blurring, so it is dropped. A weak top read inside another
  card's event is that card's shadow too (9H read as 8H for two frames in
  `imp.mp4`), so it does not become a glimpse. Frames are read at most 960 px
  wide (`READ_WIDTH`), the size the model was trained on.
- **Photos under the video / "Save photos to folder":** `decodeRiffleTimed`
  returns each card's event frames (`{t, card, first, last}`), and the photo of
  a decoded card is taken from its own sighting (`photos.get(card, first, last)`),
  not the highest-confidence crop read as that name anywhere in the video. A
  misread elsewhere (e.g. frame 47's 8D read as 3D) can therefore no longer stand
  in for the real card in `/shown` or in the UI. `/all` still keeps every sighting.
- **Verified on `videos/` (whole videos, every frame), current model**
  (`train.py` with imp.mp4 labels, then `finetune.py --clips 14,15`): 95.1%
  precision, 88.8% recall overall. 1/3/4/5/6.mp4 exact; 2/7.mp4 add one AD;
  14.mp4 30/45, imp.mp4 25/42, 15.mp4 9/26 (these three are in training, so
  this flatters them; they need more labelled frames). The previous model read
  1-7.mp4 exactly but only 16/42 of imp.mp4 and 2/26 of 15.mp4. Re-check
  with `ml/riffle/.venv/bin/python ml/riffle/score_videos.py`; the truth is
  `ml/riffle/data/video_truth.json`. The labelled frames (`data/real`,
  `data/test`) skip cards seen in only one frame, so do not score whole videos
  against them. Look at frames by reading the video sequentially: OpenCV seeking
  (`CAP_PROP_POS_FRAMES`) can land a frame off.
  `ml/riffle/reader.py` is the same logic in Python and is what
  `train.py` scores with; keep the two in sync. `eachFrame` visits every real
  frame once (half-frame seeks, repeats dropped) because a riffled card can
  live in one frame; two detections per frame. Models run on WebGPU when the
  browser has it (onnxruntime-web 1.22, ~50 ms/frame on Apple GPUs, identical
  scores) and fall back to wasm (~330 ms/frame). Do not go back to ort 1.18: its
  WebGPU backend calls `adapter.requestAdapterInfo`, which current Chrome removed.
  The Scan dialog's Video upload (`scanner.js`) uses this reader too.
  It reads the video **backwards** (`eachFrame(..., { reverse: true })`, seeking from
  the last frame), so cards arrive in Custom Table order (top first). The red **STOP**
  button ends the read early: the cards read so far are shown and go into the table.
  The decoder still gets frames in time order (reversed copy) and its frame ranges
  are mapped back to reading indices for the photos. After STOP a blurred card can
  decode differently than in a full read (the no-repeat rule sees fewer cards;
  imp.mp4: 10D read as 6D when stopped at 51%).
- Limit: a card that falls stuck to its neighbour shows in no frame at 60 fps
  and cannot be read; record slower riffles or at 120/240 fps.
- Older `models/cards_yolo.onnx` does not generalise to the example videos;
  `cardnet.onnx` is synthetic-only (~97% synthetic, poor on real video).

The live camera **Scan** (`scanner.js`, Roboflow inferencejs) remains the
zero-training path. The Assist, Enter, Learn and Local Video buttons were removed:
they were manual entry, unused corner templates, and the old non-riffle model.
