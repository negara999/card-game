"""finetune2.py — fine-tune on the 104 real gold-deck corner crops (+synthetic),
with a real held-out validation to measure true accuracy."""

import os, json, random, time
import numpy as np, cv2
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import cardsynth
from train import CardNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
META = "/tmp/realtpl/meta.json"


def load_real():
    meta = json.load(open(META))
    items = []
    for m in meta:
        bgr = cv2.imread(m["file"])
        if bgr is None or bgr.size == 0:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        side = int(max(h, w) * 1.35)
        canvas = np.full((side, side, 3), 246, np.uint8)
        y0 = (side - h) // 2; x0 = (side - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = rgb
        items.append({
            "img": canvas,
            "rank": cardsynth.RANKS.index(m["rank"]),
            "suit": cardsynth.SUITS.index(m["suit"]),
            "key": f"{m['rank']}{m['suit']}",
        })
    return items


class RealDs(Dataset):
    def __init__(self, data, n, seed):
        self.data = data; self.n = n; self.seed = seed
    def __len__(self): return self.n
    def __getitem__(self, i):
        rng = random.Random(self.seed + i * 104729)
        base = self.data[rng.randrange(len(self.data))]
        img = cardsynth.augment(base, rng).astype(np.float32) / 255.0
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return x, base["rank"], base["suit"]


class MixedDs(Dataset):
    def __init__(self, real, synth, n_real, n_synth, seed):
        self.real = real; self.synth = synth
        self.n_real = n_real; self.n_synth = n_synth; self.seed = seed
    def __len__(self): return self.n_real + self.n_synth
    def __getitem__(self, i):
        rng = random.Random(self.seed + i * 7919)
        pool = self.real if i < self.n_real else self.synth
        base = pool[rng.randrange(len(pool))]
        img = cardsynth.augment(base, rng).astype(np.float32) / 255.0
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return x, base["rank"], base["suit"]


def eval_real(model, items, dev):
    model.eval()
    correct = 0
    with torch.no_grad():
        for it in items:
            img = cv2.resize(it["img"], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))[None].to(dev)
            orr, oss = model(x)
            if int(orr.argmax()) == it["rank"] and int(oss.argmax()) == it["suit"]:
                correct += 1
    return correct / max(1, len(items))


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    items = load_real()
    # hold out ~1/4 per (rank,suit) deterministically
    random.Random(0).shuffle(items)
    val = items[:26]; train_real = items[26:]
    print("real train/val:", len(train_real), len(val))
    synth = cardsynth.build_bases(cardsynth.usable_fonts())

    model = CardNet()
    sd = torch.load(os.path.join(ROOT, "ml", "_best.pt"), map_location=dev)
    model.load_state_dict(sd); model.to(dev)

    ds = MixedDs(train_real, synth, n_real=12000, n_synth=12000, seed=5)
    dl = DataLoader(ds, batch_size=128, shuffle=True, num_workers=4, drop_last=True, persistent_workers=True)

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    EPOCHS = 12
    best = -1
    for ep in range(1, EPOCHS + 1):
        model.train(); t0 = time.time(); run = 0
        for i, (x, r, s) in enumerate(dl):
            x, r, s = x.to(dev), r.to(dev), s.to(dev)
            opt.zero_grad(set_to_none=True)
            orr, oss = model(x)
            loss = ce(orr, r) + ce(oss, s)
            loss.backward(); opt.step(); run += loss.item()
            if i % 60 == 0:
                print(f"ep{ep} {i}/{len(dl)} loss {run/(i+1):.3f} {(time.time()-t0)/(i+1):.2f}s/it", flush=True)
        acc = eval_real(model, val, dev)
        print(f"== ep{ep} REAL val acc={acc:.3f}", flush=True)
        if acc >= best:
            best = acc
            torch.save(model.state_dict(), os.path.join(ROOT, "ml", "_best.pt"))
    print("best real val", best)

    model.eval()
    onnx_path = os.path.join(MODELS, "cardnet.onnx")
    dummy = torch.randn(1, 3, 64, 64, device=dev)
    torch.onnx.export(model, dummy, onnx_path, input_names=["input"],
                      output_names=["rank_logits", "suit_logits"], opset_version=12,
                      do_constant_folding=True)
    print("exported", onnx_path, os.path.getsize(onnx_path) // 1024, "KB")


if __name__ == "__main__":
    main()
