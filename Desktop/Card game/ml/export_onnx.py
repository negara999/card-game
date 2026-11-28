"""export_onnx.py — export the current best checkpoint to ONNX (no retraining)."""
import os
import json
import torch
import cardsynth
from train import CardNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
CKPT = os.path.join(ROOT, "ml", "_best.pt")

model = CardNet()
state = torch.load(CKPT, map_location="cpu")
model.load_state_dict(state)
model.eval()

os.makedirs(MODELS, exist_ok=True)
onnx_path = os.path.join(MODELS, "cardnet.onnx")
dummy = torch.randn(1, 3, 64, 64)
torch.onnx.export(model, dummy, onnx_path,
                  input_names=["input"], output_names=["rank_logits", "suit_logits"],
                  opset_version=12, do_constant_folding=True)
with open(os.path.join(MODELS, "labels.json"), "w") as fh:
    json.dump({"ranks": cardsynth.RANKS, "suits": cardsynth.SUITS}, fh, indent=2)
print("exported", onnx_path, os.path.getsize(onnx_path) // 1024, "KB")
