"""Train one model.  python src/train.py --model regression|diffusion|diffusion_fix --seed 0 --steps 20000

regression     predicts the overhead image in one pass
diffusion      EDM diffusion, clean previous frame in training
diffusion_fix  the same, but the previous frame gets random noise in training and the model is told how much
All three see the cameras (a random non-empty subset of the five) and the previous overhead frame moved into the
current car frame. Checkpoints every 1,000 steps; a stopped run resumes.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import Diffusion, Regressor, make_prev

ROOT = Path(__file__).resolve().parents[1]
BATCH, LR, WARMUP, EMA = 16, 2e-4, 1000, 0.999
P_FIRST = 0.1                  # share of training examples with no previous frame (the first frame of a drive)
PREV_SIGMA_MAX = 0.7           # the fix: noise on the previous frame is drawn from U(0, 0.7) in training


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def split_files(split):
    """train: all prepared training segments. dev: validation segments 1-10 by name. test: 11-50 (prereg.md)."""
    if split == "train":
        return sorted((ROOT / "data" / "processed" / "training").glob("*.npz"))
    val = sorted((ROOT / "data" / "processed" / "validation").glob("*.npz"))
    names = [l.strip().replace(".parquet", ".npz") for l in open(ROOT / "logs" / "segments_validation.txt")]
    pick = set(names[:10] if split == "dev" else names[10:50])
    return [f for f in val if f.name in pick]


def load_segments(files, limit=0):
    segs = []
    for f in files[: limit or None]:
        z = np.load(f)
        segs.append({k: z[k] for k in ("bev", "mask", "src", "cams", "intr", "extr", "cam_h", "pose", "boxes")} | {"name": f.stem})
    return segs


def target_image(bev, mask):
    """uint8 (.., G, G, 3), bool (.., G, G) -> float (.., 4, G, G): RGB in [-1, 1] (0 where no data), has-data +1/-1."""
    rgb = torch.as_tensor(bev).float() / 127.5 - 1
    m = torch.as_tensor(mask)
    rgb = rgb * m[..., None]
    return torch.cat([rgb.movedim(-1, -3), (m.float() * 2 - 1).unsqueeze(-3)], -3)


def cam_batch(segs, pairs, dev):
    """Camera inputs for a list of (segment index, frame)."""
    cams = np.stack([segs[i]["cams"][t] for i, t in pairs])
    return {"cams": (torch.as_tensor(cams).float() / 127.5 - 1).permute(0, 1, 4, 2, 3).to(dev),
            "intr": torch.as_tensor(np.stack([segs[i]["intr"] for i, _ in pairs])).float().to(dev),
            "extr": torch.as_tensor(np.stack([segs[i]["extr"] for i, _ in pairs])).float().to(dev),
            "cam_h": torch.as_tensor(np.stack([segs[i]["cam_h"] for i, _ in pairs])).float().to(dev)}


def rel_pose(seg, t):
    """inverse(pose at t) @ pose at t-1: moves points from the previous car frame into the current one."""
    return np.linalg.inv(seg["pose"][t]) @ seg["pose"][t - 1]


def train_batch(segs, rng, dev, fix):
    pairs = []
    for _ in range(BATCH):
        i = int(rng.integers(len(segs)))
        pairs.append((i, int(rng.integers(len(segs[i]["bev"])))))
    b = cam_batch(segs, pairs, dev)
    target = torch.stack([target_image(segs[i]["bev"][t], segs[i]["mask"][t]) for i, t in pairs]).to(dev)
    first = np.array([t == 0 or rng.random() < P_FIRST for _, t in pairs])
    prev_img = torch.stack([target_image(segs[i]["bev"][max(t - 1, 0)], segs[i]["mask"][max(t - 1, 0)]) for i, t in pairs]).to(dev)
    rel = torch.as_tensor(np.stack([rel_pose(segs[i], max(t, 1)) for i, t in pairs])).float().to(dev)
    sig = torch.as_tensor(rng.uniform(0, PREV_SIGMA_MAX, BATCH) if fix else np.zeros(BATCH)).float().to(dev)
    prev = make_prev(prev_img, rel, sig if fix else None)
    f = torch.as_tensor(first).to(dev)
    prev = torch.where(f[:, None, None, None], make_prev(None, rel), prev)
    sig = torch.where(f, torch.zeros_like(sig), sig)
    keep = rng.random((BATCH, 5)) < 0.7                      # each camera is kept with probability 0.7 ...
    keep[np.arange(BATCH), rng.integers(0, 3, BATCH)] = True  # ... and one of the three front cameras always is
    return b, target, prev, sig, torch.as_tensor(keep).to(dev)


def build(model, **kw):
    return Regressor(**kw) if model == "regression" else Diffusion(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["regression", "diffusion", "diffusion_fix"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=0, help="use only this many segments (speed check)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    dev = device()
    run = ROOT / "runs" / f"{a.model}_s{a.seed}{a.tag}"
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    files = split_files("train")
    segs = load_segments(files, a.limit)
    net = build(a.model).to(dev)
    ema = build(a.model).to(dev)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    step, t_used = 0, 0.0
    ck = run / "checkpoint.pt"
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"]); opt.load_state_dict(c["opt"])
        step, t_used = c["step"], c["seconds"]
        rng = np.random.default_rng(a.seed * 1000 + step)
        print("resumed at step", step, flush=True)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"{a.model} seed {a.seed}: {n_par / 1e6:.1f}M parameters, {len(segs)} segments, device {dev}", flush=True)
    log = open(run / "log.csv", "a", newline="")
    w = csv.writer(log)
    t0, acc = time.time(), []
    while step < a.steps:
        b, target, prev, sig, keep = train_batch(segs, rng, dev, a.model == "diffusion_fix")
        lr = LR * min(1.0, (step + 1) / WARMUP) * (0.5 * (1 + np.cos(np.pi * step / a.steps)) * 0.9 + 0.1)
        for g in opt.param_groups:
            g["lr"] = lr
        loss = net.loss(b, target, prev, sig, keep)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - EMA)
        step += 1
        acc.append(loss.item())
        if step % 100 == 0:
            el = t_used + time.time() - t0
            w.writerow([step, f"{np.mean(acc):.5f}", f"{el:.0f}"]); log.flush()
            print(f"step {step} loss {np.mean(acc):.4f} {el:.0f}s", flush=True)
            acc = []
        if step % 1000 == 0 or step == a.steps:
            torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                        "seconds": t_used + time.time() - t0}, ck)
    meta = {"model": a.model, "seed": a.seed, "steps": a.steps, "parameters": n_par, "segments": len(segs), "batch": BATCH,
            "seconds": t_used + time.time() - t0, "train_files": [f.name for f in files[: a.limit or None]]}
    torch.save({"state": ema.state_dict(), "meta": meta}, run / "model.pt")
    json.dump(meta, open(run / "meta.json", "w"), indent=1)
    print("saved", run / "model.pt", flush=True)


if __name__ == "__main__":
    main()
