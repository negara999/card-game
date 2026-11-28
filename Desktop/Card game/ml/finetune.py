"""
finetune.py — fine-tune the rank+suit model on the real gold deck, using the
confirmed order of the `full` video, mixed with synthetic data so other decks
still work.

Order: ranks 2..K with suits [H,S,C,D]; aces with suits [C,D,H,S].
"""

import os
import glob
import random
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import cardsynth
from train import CardNet, evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
CORNERS = "/tmp/corners52b"          # rendered corner crops c_00..c_51

RANKS_ORDER = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS_MID = ["H", "S", "C", "D"]
SUITS_ACE = ["C", "D", "H", "S"]


def build_order():
    order = []
    for r in RANKS_ORDER:
        for s in SUITS_MID:
            order.append((r, s))
    for s in SUITS_ACE:
        order.append(("A", s))
    return order


def is_red(suit):
    return suit in ("H", "D")


def load_real_bases():
    order = build_order()
    assert len(order) == 52
    bases = []
    skipped = 0
    for k, (rank, suit) in enumerate(order):
        p = os.path.join(CORNERS, f"c_{k:02d}.png")
        if not os.path.exists(p):
            skipped += 1
            continue
        bgr = cv2.imread(p)
        if bgr is None:
            skipped += 1
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        b, gg, r = bgr[:, :, 0].astype(int), bgr[:, :, 1].astype(int), bgr[:, :, 2].astype(int)
        redfrac = ((r > 120) & ((r - gg) > 45) & ((r - b) > 35)).mean()
        blackfrac = (g < 100).mean()
        red_like = redfrac > blackfrac
        if is_red(suit) != red_like:
            skipped += 1
            continue
        # pad to square so augmentation has context, resize to a comfortable size
        h, w = rgb.shape[:2]
        side = int(max(h, w) * 1.35)
        canvas = np.full((side, side, 3), 245, np.uint8)
        y0 = (side - h) // 2; x0 = (side - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = rgb
        bases.append({
            "img": canvas,
            "rank": cardsynth.RANKS.index(rank),
            "suit": cardsynth.SUITS.index(suit),
        })
    print(f"real bases: {len(bases)}  (skipped {skipped})")
    return bases


class MixedDataset(Dataset):
    def __init__(self, real_bases, synth_bases, n_real, n_synth, seed=0):
        self.real = real_bases
        self.synth = synth_bases
        self.n_real = n_real
        self.n_synth = n_synth
        self.seed = seed

    def __len__(self):
        return self.n_real + self.n_synth

    def __getitem__(self, idx):
        rng = random.Random(self.seed + idx * 7919)
        pool = self.real if idx < self.n_real else self.synth
        base = pool[rng.randrange(len(pool))]
        img = cardsynth.augment(base, rng).astype(np.float32) / 255.0
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return x, base["rank"], base["suit"]


def main():
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)

    real = load_real_bases()
    synth = cardsynth.build_bases(cardsynth.usable_fonts())

    model = CardNet()
    model.load_state_dict(torch.load(os.path.join(ROOT, "ml", "_best.pt"), map_location=dev))
    model.to(dev)
    for p in model.parameters():
        p.requires_grad = True

    EPOCHS = 6
    BATCH = 128
    n_real = 6000
    n_synth = 18000
    ds = MixedDataset(real, synth, n_real, n_synth, seed=42)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4, drop_last=True, persistent_workers=True)
    val = DataLoader(cardsynth.CardCornerDataset(3000, synth, seed=7), batch_size=BATCH, num_workers=0)

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    best = 0.0
    for ep in range(1, EPOCHS + 1):
        model.train(); t0 = time.time(); run = 0.0
        for i, (x, r, s) in enumerate(dl):
            x, r, s = x.to(dev), r.to(dev), s.to(dev)
            opt.zero_grad(set_to_none=True)
            orr, oss = model(x)
            loss = ce(orr, r) + ce(oss, s)
            loss.backward(); opt.step()
            run += loss.item()
            if i % 40 == 0:
                print(f"ft ep{ep} {i}/{len(dl)} loss {run/(i+1):.3f} {(time.time()-t0)/(i+1):.2f}s/it", flush=True)
        acc = evaluate(model, val, dev)
        print(f"== ft epoch {ep} val_synth_acc={acc:.4f}", flush=True)
        if acc >= best or ep == EPOCHS:
            best = max(best, acc)
            torch.save(model.state_dict(), os.path.join(ROOT, "ml", "_best.pt"))

    model.eval()
    onnx_path = os.path.join(MODELS, "cardnet.onnx")
    dummy = torch.randn(1, 3, 64, 64, device=dev)
    torch.onnx.export(model, dummy, onnx_path, input_names=["input"],
                      output_names=["rank_logits", "suit_logits"], opset_version=12,
                      do_constant_folding=True)
    print("exported", onnx_path, os.path.getsize(onnx_path) // 1024, "KB")


if __name__ == "__main__":
    main()
