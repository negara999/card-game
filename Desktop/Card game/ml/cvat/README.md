# CVAT auto-annotation with `cards_riffle.onnx`

Turns the app's existing card detector into a CVAT serverless function, so CVAT
can **pre-label card indexes for you** instead of you drawing every box. Each
detection is a rectangle around a card's corner index, labelled with the card
name (`AS`, `KH`, `10D`, …). You then open the job, fix the odd miss, and export.

This is the "a variant": CVAT + your model, no manual drawing.

## Files

| File | Job |
|---|---|
| `function.yaml` | Nuclio spec + the 52 CVAT labels |
| `main.py` | Nuclio `init_context` / `handler` (CVAT serverless protocol) |
| `model_handler.py` | onnxruntime + OpenCV YOLO decoder (no Ultralytics/PyTorch) |
| `annotate.py` | run the same code locally on an image or video frame |
| `deploy.sh` | copy the model and `nuctl deploy` it into CVAT |
| `model/` | build context copy of the model (git-ignored) |

Class order is `AS AH AC AD 2S … KD`, matching the model's exported metadata.

## 1. Test locally (no CVAT needed)

```bash
python3 ml/cvat/annotate.py ml/riffle/data/test/1_0002_AS.jpg --draw /tmp/out.jpg
python3 ml/cvat/annotate.py videos/5.mp4 --at 1.2 --draw /tmp/frame.jpg
```

It prints the exact JSON CVAT would receive and can draw the boxes. By default it
runs the **two-spot mosaic read** used by the app (`mosaicRead`): it finds the
two likeliest index spots, crops each tight, resizes the index to ~140 px, and
re-reads both. That is what makes tilted / close-up 4K frames such as
`videos/14.mp4` readable. Use `--single` for one pass (faster, less robust).

Tune with `--threshold` (default `0.15`) and `--class-agnostic` (single-pass).

## 2. Deploy into CVAT

Start CVAT with the serverless overlay and install `nuctl` 1.13.0, per
<https://docs.cvat.ai/docs/administration/community/advanced/installation_automatic_annotation/>:

```bash
docker compose -f docker-compose.yml \
  -f components/serverless/docker-compose.serverless.yml up -d
```

Then from the CVAT checkout:

```bash
./ml/cvat/deploy.sh        # or the absolute path to this folder
nuctl get functions --platform local   # cvat-card-reader should be ready
```

`deploy.sh` copies `models/cards_riffle.onnx` into `ml/cvat/model/` (Nuclio only
sees the function directory) and deploys with the same flags as CVAT's own
`serverless/deploy_cpu.sh`.

Quick smoke test of the function itself:

```bash
python3 ml/cvat/annotate.py videos/5.mp4 --at 1.2 --request /tmp/input.json
cat /tmp/input.json | nuctl invoke cvat-card-reader -c 'application/json'
```

## 3. Use it in the CVAT UI

1. Open a task (images or a video).
2. **AI Tools → Automatic annotation** (older builds: **Detect**).
3. Pick **Card reader (cards_riffle.onnx)**, map its `AS … KD` labels to your
   task labels, set a threshold, and run.
4. Review/correct, then **Export** e.g. as **Ultralytics YOLO** — that export
   can be fed straight back into `ml/riffle/` for retraining.

## Notes / limits

- The model detects the **corner index**, not the whole card. Boxes are small
  and oriented arbitrarily; that is exactly what the app reads.
- It was trained on riffle/deal frames at ~960 px wide. Frames are downscaled to
  960 before reading (like `reader.py`); the mosaic re-read handles tilted,
  close-up 4K footage (`videos/14.mp4`) that a single pass misses.
- Very blurred frames or an index hidden under a thumb can still be missed; those
  are the frames to fix by hand in CVAT, which is the point of pre-labeling.
- CVAT Community's serverless path (used here) is the legacy Nuclio protocol
  (`{"image": base64}` → `[{confidence,label,points,type}]`). Newer CVAT builds
  also offer the `cvat_sdk.auto_annotation` agent flow; the detector core here
  (`model_handler.CardDetector`) works unchanged in either.