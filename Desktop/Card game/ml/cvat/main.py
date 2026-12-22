"""Nuclio entry point for CVAT auto-annotation with cards_riffle.onnx.

CVAT sends {"image": "<base64 JPEG/PNG>", "threshold": <float>} and expects a
JSON list of shapes back:

    [{"confidence": "0.91", "label": "AS", "points": [xtl, ytl, xbr, ybr],
      "type": "rectangle"}, ...]

One rectangle per detected card index, labelled with the card name.
"""
import base64
import io
import json

from model_handler import CardDetector
from PIL import Image

MODEL_PATH = "/opt/nuclio/model/cards_riffle.onnx"
DEFAULT_THRESHOLD = 0.15


def init_context(context):
    context.logger.info("Loading cards_riffle.onnx...")
    context.user_data.model = CardDetector(MODEL_PATH)
    context.logger.info("Card detector ready")


def handler(context, event):
    data = event.body
    if isinstance(data, (bytes, bytearray)):
        data = json.loads(data)
    buf = io.BytesIO(base64.b64decode(data["image"]))
    threshold = float(data.get("threshold", DEFAULT_THRESHOLD))
    image = Image.open(buf).convert("RGB")
    results = context.user_data.model.infer(image, threshold)
    return context.Response(
        body=json.dumps(results), headers={}, content_type="application/json", status_code=200
    )