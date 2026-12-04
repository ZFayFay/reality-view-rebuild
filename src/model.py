"""Models: a camera encoder with no camera identity, a U-Net over the overhead grid that reads the camera tokens by
cross-attention, and the EDM diffusion wrapper (Karras et al., 2022). The regression model is the same U-Net run once.

The image the models produce has 4 channels on the 128 x 128 grid: RGB in [-1, 1] (0 where there is no data) and a
"has data" channel (+1 / -1).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, HALF = 128, 19.2
IMG_H, IMG_W, PATCH = 128, 192, 16
SIGMA_DATA, P_MEAN, P_STD = 0.5, -1.2, 1.2
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80.0, 7.0


def gn(c):
    return nn.GroupNorm(min(32, c // 4), c)


def fourier(x, dim):
    """x (B,) -> (B, dim) sinusoidal features."""
    f = torch.exp(torch.linspace(0, math.log(1000.0), dim // 2, device=x.device))
    a = x[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class Res(nn.Module):
    def __init__(self, cin, cout, emb):
        super().__init__()
        self.n1, self.c1 = gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.e = nn.Linear(emb, cout)
        self.n2, self.c2 = gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x))) + self.e(e)[:, :, None, None]
        return self.c2(F.silu(self.n2(h))) + self.skip(x)


class Cross(nn.Module):
    """Grid cells look at the camera tokens."""

    def __init__(self, c, d, heads=4):
        super().__init__()
        self.n, self.kv = gn(c), nn.Linear(d, c)
        self.att = nn.MultiheadAttention(c, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.SiLU(), nn.Linear(2 * c, c))
        self.pos = nn.Linear(32, c)

    def forward(self, x, tok, pad):
        B, C, H, W = x.shape
        # where each cell is on the ground (forward, left), so it can be matched to the camera rays
        ys, xs = torch.meshgrid(torch.linspace(1, -1, H, device=x.device), torch.linspace(1, -1, W, device=x.device), indexing="ij")
        f = 2.0 ** torch.arange(8, device=x.device) * math.pi / 2
        xy = torch.stack([ys, xs], -1).reshape(-1, 2, 1) * f
        pos = self.pos(torch.cat([xy.sin(), xy.cos()], -1).flatten(1).to(x.dtype))
        q = self.n(x).flatten(2).transpose(1, 2) + pos[None]
        kv = self.kv(tok)
        h = q + self.att(q, kv, kv, key_padding_mask=pad, need_weights=False)[0]
        h = h + self.ff(h)
        return x + (h - q).transpose(1, 2).reshape(B, C, H, W)


class CamEncoder(nn.Module):
    """Each camera image -> 8 x 12 tokens. A token knows its viewing ray in the car frame and where its camera sits,
    both from the calibration, and nothing else about which camera it came from."""

    def __init__(self, d, w=64):
        super().__init__()
        chans = [3, w, 2 * w, 4 * w, d]
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), gn(b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), gn(b), nn.SiLU()]
        self.cnn = nn.Sequential(*layers)
        self.ray = nn.Sequential(nn.Linear(6, d), nn.SiLU(), nn.Linear(d, d))
        self.out = nn.LayerNorm(d)

    @staticmethod
    def rays(intr, extr, cam_h):
        """intr (B, 5, 4) f_u f_v c_u c_v; extr (B, 5, 4, 4) camera to car; cam_h (B, 5) valid image rows.
        Returns ray features (B, 5, 8, 12, 6) and a mask of tokens that lie below the image (B, 5, 8, 12).
        Waymo camera frame: x out of the lens, y to the left, z up."""
        dev = intr.device
        v, u = torch.meshgrid(torch.arange(IMG_H // PATCH, device=dev) * PATCH + PATCH / 2,
                              torch.arange(IMG_W // PATCH, device=dev) * PATCH + PATCH / 2, indexing="ij")
        fu, fv, cu, cv = [intr[..., i][..., None, None] for i in range(4)]
        d = torch.stack([torch.ones_like(u).expand(fu.shape[0], fu.shape[1], -1, -1), -(u - cu) / fu, -(v - cv) / fv], -1)
        d = d / d.norm(dim=-1, keepdim=True)
        d = torch.einsum("bcij,bchwj->bchwi", extr[..., :3, :3], d)
        pos = (extr[..., :3, 3] / 5.0)[:, :, None, None].expand_as(d)
        return torch.cat([d, pos], -1), v[None, None] > cam_h[..., None, None]

    def forward(self, cams, intr, extr, cam_h, keep):
        """cams (B, 5, 3, H, W) in [-1, 1]; keep (B, 5) bool, cameras in use. Returns tokens (B, 480, d), pad (B, 480)."""
        B = cams.shape[0]
        f = self.cnn(cams.flatten(0, 1))
        f = f.reshape(B, 5, f.shape[1], f.shape[2], f.shape[3]).permute(0, 1, 3, 4, 2)
        r, below = self.rays(intr, extr, cam_h)
        tok = self.out(f + self.ray(r)).flatten(1, 3)
        pad = (below | ~keep[:, :, None, None]).flatten(1)
        return tok, pad


class UNet(nn.Module):
    """in: the noisy image (4), the previous frame moved into the current frame (4) and where that is known (1)."""

    def __init__(self, base=96, mults=(1, 2, 3, 4), d=384, attn_from=2):
        super().__init__()
        emb = 4 * base
        self.base = base
        self.emb = nn.Sequential(nn.Linear(2 * base, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.cam = CamEncoder(d)
        ch = [base * m for m in mults]
        self.inp = nn.Conv2d(9, ch[0], 3, padding=1)
        self.down, self.dcross, self.pool = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = ch[0]
        for i, co in enumerate(ch):
            self.down.append(nn.ModuleList([Res(c, co, emb), Res(co, co, emb)]))
            self.dcross.append(Cross(co, d) if i >= attn_from else None)
            self.pool.append(nn.Conv2d(co, co, 3, stride=2, padding=1) if i < len(ch) - 1 else None)
            c = co
        self.mid1, self.midx, self.mid2 = Res(c, c, emb), Cross(c, d), Res(c, c, emb)
        self.up, self.ucross = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(len(ch))):
            self.up.append(nn.ModuleList([Res(c + ch[i], ch[i], emb), Res(ch[i], ch[i], emb)]))
            self.ucross.append(Cross(ch[i], d) if i >= attn_from else None)
            c = ch[i]
        self.out = nn.Sequential(gn(c), nn.SiLU(), nn.Conv2d(c, 4, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def encode(self, b, keep):
        return self.cam(b["cams"], b["intr"], b["extr"], b["cam_h"], keep)

    def forward(self, x, c_noise, prev, prev_sigma, cam):
        """x (B, 4, G, G); c_noise (B,); prev (B, 5, G, G); prev_sigma (B,) noise level put on prev; cam = encode(...)."""
        tok, pad = cam
        e = self.emb(torch.cat([fourier(c_noise, self.base), fourier(prev_sigma, self.base)], -1))
        h = self.inp(torch.cat([x, prev], 1))
        skips = []
        for (r1, r2), cr, pool in zip(self.down, self.dcross, self.pool):
            h = r2(r1(h, e), e)
            if cr is not None:
                h = cr(h, tok, pad)
            skips.append(h)
            if pool is not None:
                h = pool(h)
        h = self.mid2(self.midx(self.mid1(h, e), tok, pad), e)
        for (r1, r2), cr in zip(self.up, self.ucross):
            s = skips.pop()
            if h.shape[-1] != s.shape[-1]:
                h = F.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = r2(r1(torch.cat([h, s], 1), e), e)
            if cr is not None:
                h = cr(h, tok, pad)
        return self.out(h)


def loss_weights(target):
    """RGB counts only where there is data; the has-data channel counts everywhere."""
    has = (target[:, 3:4] > 0).float()
    return torch.cat([has.expand(-1, 3, -1, -1), torch.ones_like(has)], 1)


class Diffusion(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.net = UNet(**kw)

    def denoise(self, x, sigma, prev, prev_sigma, cam):
        s = sigma[:, None, None, None]
        c_skip = SIGMA_DATA ** 2 / (s ** 2 + SIGMA_DATA ** 2)
        c_out = s * SIGMA_DATA / (s ** 2 + SIGMA_DATA ** 2).sqrt()
        c_in = 1 / (s ** 2 + SIGMA_DATA ** 2).sqrt()
        return c_skip * x + c_out * self.net(c_in * x, sigma.log() / 4, prev, prev_sigma, cam)

    def loss(self, b, target, prev, prev_sigma, keep):
        B = target.shape[0]
        sigma = (torch.randn(B, device=target.device) * P_STD + P_MEAN).exp()
        x = target + torch.randn_like(target) * sigma[:, None, None, None]
        d = self.denoise(x, sigma, prev, prev_sigma, self.net.encode(b, keep))
        lam = (sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2
        w = loss_weights(target)
        return (lam[:, None, None, None] * w * (d - target) ** 2).sum() / w.sum()

    @torch.no_grad()
    def sample(self, b, prev, prev_sigma, keep, steps=32, noise=None):
        """Heun sampler. Returns the image (B, 4, G, G)."""
        B, dev = prev.shape[0], prev.device
        cam = self.net.encode(b, keep)
        i = torch.arange(steps, device=dev)
        t = (SIGMA_MAX ** (1 / RHO) + i / (steps - 1) * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
        t = torch.cat([t, torch.zeros(1, device=dev)])
        x = (noise if noise is not None else torch.randn(B, 4, GRID, GRID, device=dev)) * t[0]
        for k in range(steps):
            s = t[k].expand(B)
            d = (x - self.denoise(x, s, prev, prev_sigma, cam)) / t[k]
            xn = x + (t[k + 1] - t[k]) * d
            if t[k + 1] > 0:
                d2 = (xn - self.denoise(xn, t[k + 1].expand(B), prev, prev_sigma, cam)) / t[k + 1]
                xn = x + (t[k + 1] - t[k]) * (d + d2) / 2
            x = xn
        return x


class Regressor(nn.Module):
    """The same U-Net, run once with an empty image as input."""

    def __init__(self, **kw):
        super().__init__()
        self.net = UNet(**kw)

    def forward(self, b, prev, prev_sigma, keep):
        z = torch.zeros(prev.shape[0], 4, GRID, GRID, device=prev.device)
        return self.net(z, torch.zeros(prev.shape[0], device=prev.device), prev, prev_sigma, self.net.encode(b, keep))

    def loss(self, b, target, prev, prev_sigma, keep):
        w = loss_weights(target)
        return (w * (self(b, prev, prev_sigma, keep) - target) ** 2).sum() / w.sum()

    @torch.no_grad()
    def sample(self, b, prev, prev_sigma, keep, **_):
        return self(b, prev, prev_sigma, keep)


def warp_prev(img, rel):
    """Move an overhead image from the previous car frame into the current one.
    img (B, C, G, G); rel (B, 4, 4) = inverse(current pose) @ previous pose. Returns the moved image and a (B, 1, G, G)
    map of cells that had a source. Grid: row 0 is far ahead (x = +HALF), column 0 is far left (y = +HALF)."""
    R, t = rel[:, :2, :2], rel[:, :2, 3]
    M = torch.tensor([[0.0, -1.0], [-1.0, 0.0]], device=img.device, dtype=img.dtype)
    A = M @ R.transpose(1, 2) @ M
    bvec = -(M @ R.transpose(1, 2) @ t[:, :, None]) / HALF
    grid = F.affine_grid(torch.cat([A, bvec], 2), list(img.shape), align_corners=False)
    out = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    ok = F.grid_sample(torch.ones_like(img[:, :1]), grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return out, ok


def make_prev(prev_img, rel, sigma=None, noise=None):
    """Build the 5-channel 'previous frame' input. prev_img (B, 4, G, G) or None for the first frame.
    sigma (B,): noise added to the previous frame (the fix); None or 0 = clean."""
    if prev_img is None:
        B = rel.shape[0]
        return torch.cat([torch.zeros(B, 3, GRID, GRID, device=rel.device), -torch.ones(B, 1, GRID, GRID, device=rel.device),
                          torch.zeros(B, 1, GRID, GRID, device=rel.device)], 1)
    w, ok = warp_prev(prev_img, rel)
    w = torch.cat([w[:, :3], torch.where(ok > 0, w[:, 3:4], -torch.ones_like(ok))], 1)
    if sigma is not None:
        w = w + (noise if noise is not None else torch.randn_like(w)) * sigma[:, None, None, None]
    return torch.cat([w, ok], 1)
