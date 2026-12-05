"""The object reader: a small network that marks vehicle footprints on an overhead image. It is trained on TRUE
overhead images and the 3D box labels, then frozen, and is the same for every model it scores.
    python src/reader.py          # trains and saves runs/reader/model.pt, prints its accuracy on the dev segments
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from metrics import footprint, match_counts, read_centers, vehicles
from train import ROOT, device, load_segments, split_files, target_image

STEPS, BATCH, LR = 4000, 32, 1e-3


class Reader(nn.Module):
    def __init__(self, w=32):
        super().__init__()
        blk = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())
        self.d1, self.d2, self.d3 = blk(4, w), blk(w, 2 * w), blk(2 * w, 4 * w)
        self.u2, self.u1 = blk(6 * w, 2 * w), blk(3 * w, w)
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        a = self.d1(x)
        b = self.d2(F.avg_pool2d(a, 2))
        c = self.d3(F.avg_pool2d(b, 2))
        b = self.u2(torch.cat([F.interpolate(c, scale_factor=2.0), b], 1))
        a = self.u1(torch.cat([F.interpolate(b, scale_factor=2.0), a], 1))
        return self.out(a)[:, 0]


def shown(img):
    """What a person would see: color only where the image says there is data. img (B, 4, G, G) float in [-1, 1]."""
    has = (img[:, 3:4] > 0).float()
    return torch.cat([img[:, :3] * has, has * 2 - 1], 1)


def load_reader(dev):
    net = Reader().to(dev)
    net.load_state_dict(torch.load(ROOT / "runs" / "reader" / "model.pt", map_location=dev, weights_only=True))
    return net.eval()


@torch.no_grad()
def read_images(net, imgs_u8, dev, batch=64):
    """imgs_u8 (N, 4, G, G) uint8 as saved by the rollout -> probabilities (N, G, G) numpy."""
    out = []
    for i in range(0, len(imgs_u8), batch):
        x = torch.as_tensor(imgs_u8[i:i + batch]).float().to(dev) / 127.5 - 1
        out.append(torch.sigmoid(net(shown(x))).cpu().numpy())
    return np.concatenate(out)


def true_u8(seg):
    """The true overhead images of a segment in the saved rollout format (T, 4, G, G) uint8."""
    return ((target_image(seg["bev"], seg["mask"]) + 1) * 127.5).round().clamp(0, 255).byte().numpy()


def main():
    dev = device()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    segs = load_segments(split_files("train"))
    net = Reader().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    for step in range(1, STEPS + 1):
        pick = [(int(i), int(rng.integers(len(segs[i]["bev"])))) for i in rng.integers(len(segs), size=BATCH)]
        x = torch.stack([target_image(segs[i]["bev"][t], segs[i]["mask"][t]) for i, t in pick]).to(dev)
        y = torch.as_tensor(np.stack([footprint(vehicles(segs[i]["boxes"], t, 1)) for i, t in pick])).float().to(dev)
        for g in opt.param_groups:
            g["lr"] = LR * 0.5 * (1 + np.cos(np.pi * step / STEPS))
        loss = F.binary_cross_entropy_with_logits(net(x), y, pos_weight=torch.tensor(3.0, device=dev))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 500 == 0:
            print(f"reader step {step} loss {loss.item():.4f}", flush=True)
    (ROOT / "runs" / "reader").mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), ROOT / "runs" / "reader" / "model.pt")
    net.eval()
    tot = np.zeros(4)
    for s in load_segments(split_files("dev")):
        p = read_images(net, true_u8(s), dev)
        for t in range(len(p)):
            tot += match_counts(read_centers(p[t]), vehicles(s["boxes"], t))
    acc = {"dev_labeled_vehicles": int(tot[0]), "dev_recall": tot[1] / max(tot[0], 1), "dev_read_blobs": int(tot[2]),
           "dev_share_of_blobs_with_no_vehicle": tot[3] / max(tot[2], 1)}
    json.dump(acc, open(ROOT / "runs" / "reader" / "meta.json", "w"), indent=1)
    print("reader on true dev images:", acc, flush=True)


if __name__ == "__main__":
    main()
