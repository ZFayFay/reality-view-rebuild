"""Rollouts: each model draws every frame of a segment from the cameras and its OWN previous frame, never the true one.
    python src/evaluate.py --split dev      # the fix model at three noise levels; picks the level, writes results/dev_choice.json
    python src/evaluate.py --split test     # every variant below; one file per variant in results/test_runs/
Each file holds the generated images (segments, frames, 4, 128, 128) uint8, so every score can be recomputed later
without sampling again. A finished variant is skipped when the command is run again.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from metrics import GRID, LATE, image_error
from model import make_prev
from train import ROOT, build, cam_batch, device, load_segments, rel_pose, split_files, target_image

CHUNK = 20
ALL, FRONT3 = [True] * 5, [True, True, True, False, False]
FIX_LEVELS = [0.0, 0.1, 0.3]       # noise put on the previous frame at run time; the level is chosen on dev


def variants(split, level):
    """name -> (run folder, sampling steps, cameras, noise level on the previous frame, use the true previous frame)."""
    if split == "dev":
        return {f"fix_s0_level{l:g}": ("diffusion_fix_s0", 32, ALL, l, False) for l in FIX_LEVELS}
    v = {"regression_s0": ("regression_s0", 1, ALL, 0.0, False)}
    for s in (0, 1):
        v[f"diffusion_s{s}"] = (f"diffusion_s{s}", 32, ALL, 0.0, False)
        v[f"fix_s{s}"] = (f"diffusion_fix_s{s}", 32, ALL, level, False)
    for s in (0, 1):
        v[f"fix_front3_s{s}"] = (f"diffusion_fix_s{s}", 32, FRONT3, level, False)
        v[f"fix_4steps_s{s}"] = (f"diffusion_fix_s{s}", 4, ALL, level, False)
    v["regression_front3_s0"] = ("regression_s0", 1, FRONT3, 0.0, False)
    v["diffusion_teacher_s0"] = ("diffusion_s0", 32, ALL, 0.0, True)
    return v


def load_model(run, dev):
    ck = torch.load(ROOT / "runs" / run / "model.pt", map_location="cpu", weights_only=False)
    net = build(ck["meta"]["model"])
    net.load_state_dict(ck["state"])
    return net.to(dev).eval()


@torch.no_grad()
def rollout(net, segs, dev, steps, cams, level, teacher, label=""):
    """Returns (S, T, 4, G, G) uint8. The noise for frame t of segment i depends only on (i, t), so every variant gets
    the same noise and differences between variants are paired."""
    T = min(len(s["bev"]) for s in segs)
    out = np.zeros((len(segs), T, 4, GRID, GRID), np.uint8)
    t0 = time.time()
    for a in range(0, len(segs), CHUNK):
        part = segs[a:a + CHUNK]
        S = len(part)
        keep = torch.tensor(cams, device=dev).expand(S, 5)
        prev_out = None
        for t in range(T):
            g = torch.Generator().manual_seed(1_000_000 + 1000 * a + t)
            z = torch.randn(S, 4, GRID, GRID, generator=g).to(dev)
            zp = torch.randn(S, 4, GRID, GRID, generator=g).to(dev)
            b = cam_batch(part, [(i, t) for i in range(S)], dev)
            rel = torch.as_tensor(np.stack([rel_pose(s, max(t, 1)) for s in part])).float().to(dev)
            if t == 0:
                prev, sig = make_prev(None, rel), torch.zeros(S, device=dev)
            else:
                src = torch.stack([target_image(s["bev"][t - 1], s["mask"][t - 1]) for s in part]).to(dev) if teacher else prev_out
                sig = torch.full((S,), float(level), device=dev)
                prev = make_prev(src, rel, sig if level > 0 else None, zp)
            prev_out = net.sample(b, prev, sig, keep, steps=steps, noise=z).clamp(-1, 1)
            out[a:a + S, t] = ((prev_out + 1) * 127.5).round().byte().cpu().numpy()
            if (t + 1) % 20 == 0:
                done = (a * T + (t + 1) * S) / (len(segs) * T)
                print(f"  {label} {100 * done:.0f}% {time.time() - t0:.0f}s, about {(time.time() - t0) * (1 - done) / done / 60:.0f} min left", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    dev = device()
    segs = load_segments(split_files(a.split))
    level = json.load(open(ROOT / "results" / "dev_choice.json"))["level"] if a.split == "test" else None
    out_dir = ROOT / "results" / f"{a.split}_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = ROOT / "results" / f"{a.split}_log.json"
    log = json.load(open(log_f)) if log_f.exists() else {"segments": [s["name"] for s in segs], "runs": {}}
    cache = {}
    for name, (run, steps, cams, lvl, teacher) in variants(a.split, level).items():
        f = out_dir / f"{name}.npz"
        if f.exists() or (a.only and name != a.only):
            continue
        if run not in cache:
            cache = {run: load_model(run, dev)}
        t0 = time.time()
        pred = rollout(cache[run], segs, dev, steps, cams, lvl, teacher, name)
        np.savez_compressed(f, pred=pred)
        log["runs"][name] = {"run": run, "steps": steps, "cameras": cams, "level": lvl, "teacher": teacher, "seconds": time.time() - t0,
                             "frames": int(pred.shape[0] * pred.shape[1])}
        json.dump(log, open(log_f, "w"), indent=1)
        print(f"{name} {time.time() - t0:.0f}s", flush=True)
    if a.split == "dev" and not a.only:
        table = {}
        for l in FIX_LEVELS:
            pred = np.load(out_dir / f"fix_s0_level{l:g}.npz")["pred"]
            late = [image_error(pred[i], s["bev"][:pred.shape[1]], s["mask"][:pred.shape[1]])[LATE].mean() for i, s in enumerate(segs)]
            table[f"{l:g}"] = float(np.mean(late))
        best = min(table, key=table.get)
        json.dump({"level": float(best), "late_error_by_level": table, "rule": "lowest image error in the last 5 seconds on the dev segments, fix model seed 0"},
                  open(ROOT / "results" / "dev_choice.json", "w"), indent=1)
        print("dev choice:", best, table, flush=True)


if __name__ == "__main__":
    main()
