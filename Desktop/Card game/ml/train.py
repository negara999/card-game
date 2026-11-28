"""
train.py — train the rank+suit card-corner classifier and export ONNX.

Usage:
    python3 ml/train.py

Outputs:
    models/cardnet.onnx
    models/labels.json
    ml/_best.pt
"""

import os
import json
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import cardsynth

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
os.makedirs(MODELS, exist_ok=True)

TRAIN_N = int(os.environ.get("TRAIN_N", "90000"))
VAL_N = int(os.environ.get("VAL_N", "6000"))
EPOCHS = int(os.environ.get("EPOCHS", "14"))
BATCH = int(os.environ.get("BATCH", "256"))
LR = float(os.environ.get("LR", "0.003"))
WORKERS = int(os.environ.get("WORKERS", "4"))


class CardNet(nn.Module):
    def __init__(self, n_rank=13, n_suit=4):
        super().__init__()
        def block(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1, bias=False),
                nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                nn.Conv2d(co, co, 3, padding=1, bias=False),
                nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        self.features = nn.Sequential(
            block(3, 32),      # 32
            block(32, 64),     # 16
            block(64, 128),    # 8
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(256, 256),
                                  nn.ReLU(inplace=True), nn.Dropout(0.3))
        self.rank = nn.Linear(256, n_rank)
        self.suit = nn.Linear(256, n_suit)

    def forward(self, x):
        f = self.head(self.features(x))
        return self.rank(f), self.suit(f)


def accuracy(out_r, out_s, r, s):
    ar = (out_r.argmax(1) == r).float().mean().item()
    as_ = (out_s.argmax(1) == s).float().mean().item()
    both = ((out_r.argmax(1) == r) & (out_s.argmax(1) == s)).float().mean().item()
    return ar, as_, both


def evaluate(model, loader, dev):
    model.eval()
    tot_b, n = 0.0, 0
    with torch.no_grad():
        for x, r, s in loader:
            x, r, s = x.to(dev), r.to(dev), s.to(dev)
            orr, oss = model(x)
            _, _, b = accuracy(orr, oss, r, s)
            tot_b += b * x.size(0); n += x.size(0)
    return tot_b / max(1, n)


def main():
    dev = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)

    fonts = cardsynth.usable_fonts()
    bases = cardsynth.build_bases(fonts)
    print("fonts:", len(fonts), "bases:", len(bases))

    train_ds = cardsynth.CardCornerDataset(TRAIN_N, bases, seed=1)
    val_ds = cardsynth.CardCornerDataset(VAL_N, bases, seed=999)

    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                          num_workers=WORKERS, drop_last=True, persistent_workers=WORKERS > 0)
    val_dl = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    model = CardNet().to(dev)
    print("params:", sum(p.numel() for p in model.parameters()))

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ce = nn.CrossEntropyLoss()

    best = 0.0
    for ep in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        run = 0.0
        for i, (x, r, s) in enumerate(train_dl):
            x, r, s = x.to(dev), r.to(dev), s.to(dev)
            opt.zero_grad(set_to_none=True)
            orr, oss = model(x)
            loss = ce(orr, r) + ce(oss, s)
            loss.backward()
            opt.step()
            run += loss.item()
            if i % 50 == 0:
                print(f"ep{ep} {i}/{len(train_dl)} loss {run/(i+1):.3f} "
                      f"{(time.time()-t0)/(i+1):.2f}s/it", flush=True)
        sched.step()
        acc = evaluate(model, val_dl, dev)
        print(f"== epoch {ep} done in {time.time()-t0:.0f}s  val_rank+suit_acc={acc:.4f}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(ROOT, "ml", "_best.pt"))
            print("   saved best", flush=True)

    # load best and export
    model.load_state_dict(torch.load(os.path.join(ROOT, "ml", "_best.pt"), map_location=dev))
    model.eval()
    dummy = torch.randn(1, 3, 64, 64, device=dev)
    onnx_path = os.path.join(MODELS, "cardnet.onnx")
    torch.onnx.export(
        model, dummy, onnx_path,
        input_names=["input"], output_names=["rank_logits", "suit_logits"],
        opset_version=12, do_constant_folding=True,
    )
    with open(os.path.join(MODELS, "labels.json"), "w") as fh:
        json.dump({"ranks": cardsynth.RANKS, "suits": cardsynth.SUITS}, fh, indent=2)
    print("exported", onnx_path, os.path.getsize(onnx_path) // 1024, "KB")


if __name__ == "__main__":
    main()
