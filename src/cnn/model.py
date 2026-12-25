"""Method 2: CNN (M3), tone head + texture U-Net.

Most of the error in a screen photo is a per-image tone / white-balance / exposure difference;
the rest is the moire pattern and fine texture. The network therefore has two parts:

  1. ThumbEncoder + ToneHead: a global context vector g is extracted from a downscaled copy of the
     image (144x256). From it ToneHead produces a 3x3 colour matrix + bias, a monotone 16-knot tone curve
     per channel and a coarse spatial gain/offset grid (vignetting), and applies them to the input: tone(x).
  2. TextureNet: a multi-scale U-Net on [x, tone(x)], FiLM-conditioned on g.
     It predicts the remaining residual (moire, local detail).

     output = tone(x) + TextureNet(x, tone(x), g)

tex_depth=2 -> TextureNet (1, 1/2, 1/4), CNN E1 (2.8M parameters)
tex_depth=3 -> TextureNetDeep (1, 1/2, 1/4, 1/8), backbone of the final hybrid model (see src/hybrid/model.py)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

THUMB_HW = (144, 256)      # ThumbEncoder input: downscaled copy of the whole frame


class ResBlock(nn.Module):
    def __init__(self, c, d=1):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=d, dilation=d)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.gelu(self.c1(x)))


class ThumbEncoder(nn.Module):
    """144x256 thumbnail -> 9x16 feature map and a 128-dimensional global context vector g."""

    def __init__(self, g=128):
        super().__init__()
        chs = [3, 32, 64, 96, 128]
        layers = []
        for a, b in zip(chs[:-1], chs[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GELU(), ResBlock(b)]
        self.net = nn.Sequential(*layers)
        self.mlp = nn.Sequential(nn.Linear(128 + 6, g), nn.GELU(), nn.Linear(g, g))

    def forward(self, th):
        fmap = self.net(th)
        stats = torch.cat([th.mean((-2, -1)), th.std((-2, -1))], 1)
        g = self.mlp(torch.cat([fmap.mean((-2, -1)), stats], 1))
        return fmap, g


class ToneHead(nn.Module):
    """3x3 colour + bias -> monotone curve per channel -> spatial gain/offset grid.
    All output layers start at zero: tone(x) = x at the start of training."""

    def __init__(self, g=128, K=16):
        super().__init__()
        self.K = K
        self.mat = nn.Linear(g, 12)
        self.curve = nn.Linear(g, 3 * K)
        self.grid = nn.Conv2d(128, 6, 3, padding=1)
        for m in (self.mat, self.curve, self.grid):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def params(self, fmap, g):
        B = g.shape[0]
        mb = self.mat(g).view(B, 3, 4)
        M = torch.eye(3, device=g.device).unsqueeze(0) + 0.5 * torch.tanh(mb[:, :, :3])
        b = 0.3 * torch.tanh(mb[:, :, 3])
        raw = self.curve(g).view(B, 3, self.K)
        inc = torch.exp(raw[:, :, 1:].clamp(-4, 3)) / (self.K - 1)     # positive increments -> monotone
        c0 = 0.2 * torch.tanh(raw[:, :, :1])
        knots = torch.cat([c0, c0 + inc.cumsum(-1)], -1)
        grid = self.grid(fmap)
        return M, b, knots, 0.5 * torch.tanh(grid[:, :3]), 0.2 * torch.tanh(grid[:, 3:])

    def apply(self, x, box, M, b, knots, gain, off):
        B, _, H, W = x.shape
        z = torch.einsum("bij,bjhw->bihw", M, x) + b[:, :, None, None]
        pos = z.clamp(0, 1) * (self.K - 1)
        i = pos.floor().clamp(0, self.K - 2)
        t = pos - i
        il = i.long().view(B, 3, -1)
        lo = torch.gather(knots, 2, il).view(B, 3, H, W)
        hi = torch.gather(knots, 2, il + 1).view(B, 3, H, W)
        curve = lo + t * (hi - lo)                                       # piecewise-linear curve
        # slope 1 outside [0,1]: gradients still flow on overshoot
        curve = curve + torch.where(z < 0, z, torch.zeros_like(z)) + torch.where(z > 1, z - 1, torch.zeros_like(z))
        # the gain/offset grid is predicted for the whole frame; box is where this input sits in the frame
        ys = (torch.arange(H, device=x.device) + 0.5) / H
        xs = (torch.arange(W, device=x.device) + 0.5) / W
        gx = (box[:, 0, None] + box[:, 2, None] * xs[None]) * 2 - 1
        gy = (box[:, 1, None] + box[:, 3, None] * ys[None]) * 2 - 1
        coords = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), -1)
        go = F.grid_sample(torch.cat([gain, off], 1), coords, mode="bilinear",
                           padding_mode="border", align_corners=False)
        return curve * (1 + go[:, :3]) + go[:, 3:]


class TextureNet(nn.Module):
    """U-Net with two downsamplings (1, 1/2, 1/4); dilated blocks and FiLM in the middle."""

    def __init__(self, f=48, g=128):
        super().__init__()
        self.stem = nn.Conv2d(6, f, 3, padding=1)
        self.e1 = nn.Sequential(ResBlock(f), ResBlock(f))
        self.d1 = nn.Conv2d(f, 2 * f, 3, stride=2, padding=1)
        self.e2 = nn.Sequential(ResBlock(2 * f), ResBlock(2 * f, 2))
        self.d2 = nn.Conv2d(2 * f, 2 * f, 3, stride=2, padding=1)
        self.mid = nn.Sequential(*[ResBlock(2 * f, d) for d in (1, 2, 4, 8, 1, 2)])
        self.film = nn.Linear(g, 4 * f)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.u2 = nn.Conv2d(4 * f, 2 * f, 3, padding=1)
        self.r2 = ResBlock(2 * f)
        self.u1 = nn.Conv2d(3 * f, f, 3, padding=1)
        self.r1 = ResBlock(f)
        self.out = nn.Conv2d(f, 3, 3, padding=1)
        nn.init.normal_(self.out.weight, std=1e-4)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, tone, g):
        s1 = self.e1(F.gelu(self.stem(torch.cat([x, tone], 1))))
        s2 = self.e2(F.gelu(self.d1(s1)))
        m = self.mid(F.gelu(self.d2(s2)))
        sc, sh = self.film(g).chunk(2, 1)
        m = m * (1 + sc[:, :, None, None]) + sh[:, :, None, None]
        u = F.interpolate(m, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        u = self.r2(F.gelu(self.u2(torch.cat([u, s2], 1))))
        u = F.interpolate(u, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u = self.r1(F.gelu(self.u1(torch.cat([u, s1], 1))))
        return self.out(u)


class TextureNetDeep(nn.Module):
    """U-Net with three downsamplings (1, 1/2, 1/4, 1/8), channels f, 2f, 3f, 3f. At 256 px the middle part
    runs at 32x32; the receptive field covers the whole image, so it can also fix slowly varying local tone."""

    def __init__(self, f=64, g=128):
        super().__init__()
        c1, c2, c3 = f, 2 * f, 3 * f
        self.stem = nn.Conv2d(6, c1, 3, padding=1)
        self.e1 = nn.Sequential(ResBlock(c1), ResBlock(c1))
        self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.e2 = nn.Sequential(ResBlock(c2), ResBlock(c2, 2))
        self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.e3 = nn.Sequential(ResBlock(c3), ResBlock(c3, 2))
        self.d3 = nn.Conv2d(c3, c3, 3, stride=2, padding=1)
        self.mid = nn.Sequential(*[ResBlock(c3, d) for d in (1, 2, 4, 8, 1, 2)])
        self.film = nn.Linear(g, 2 * c3)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.u3 = nn.Conv2d(2 * c3, c3, 3, padding=1)
        self.r3 = ResBlock(c3)
        self.u2 = nn.Conv2d(c3 + c2, c2, 3, padding=1)
        self.r2 = ResBlock(c2)
        self.u1 = nn.Conv2d(c2 + c1, c1, 3, padding=1)
        self.r1 = ResBlock(c1)
        self.out = nn.Conv2d(c1, 3, 3, padding=1)
        nn.init.normal_(self.out.weight, std=1e-4)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def _up(a, ref):
        return F.interpolate(a, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x, tone, g):
        s1 = self.e1(F.gelu(self.stem(torch.cat([x, tone], 1))))
        s2 = self.e2(F.gelu(self.d1(s1)))
        s3 = self.e3(F.gelu(self.d2(s2)))
        m = self.mid(F.gelu(self.d3(s3)))
        sc, sh = self.film(g).chunk(2, 1)
        m = m * (1 + sc[:, :, None, None]) + sh[:, :, None, None]
        u = self.r3(F.gelu(self.u3(torch.cat([self._up(m, s3), s3], 1))))
        u = self.r2(F.gelu(self.u2(torch.cat([self._up(u, s2), s2], 1))))
        u = self.r1(F.gelu(self.u1(torch.cat([self._up(u, s1), s1], 1))))
        return self.out(u)


def full_box(B, device):
    """If the input is the whole frame its position [x0, y0, width, height] = [0, 0, 1, 1]."""
    return torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device).expand(B, 4)


class MoireCNN(nn.Module):
    """CNN (M3). Input x: [B,3,H,W], values in [0,1]. model(x) returns the cleaned image."""

    def __init__(self, features=48, knots=16, tex_depth=2):
        super().__init__()
        self.enc = ThumbEncoder()
        self.tone = ToneHead(K=knots)
        if tex_depth == 2:
            self.tex, self.pad_to = TextureNet(features), 4
        elif tex_depth == 3:
            self.tex, self.pad_to = TextureNetDeep(features), 8
        else:
            raise ValueError(f"tex_depth must be 2 or 3, got: {tex_depth}")

    def prefilter(self, x):
        """Operation applied to the input before the tone and texture stages. None in the CNN; the hybrid model
        runs its learnable Fourier filter here."""
        return x

    def forward(self, x, thumb=None, box=None, return_tone=False):
        if thumb is None:
            thumb = F.adaptive_avg_pool2d(x, THUMB_HW)
        if box is None:
            box = full_box(x.shape[0], x.device)
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.pad_to, (-W) % self.pad_to
        fmap, g = self.enc(thumb)
        with torch.autocast(device_type=x.device.type, enabled=False):     # tone and FFT in float32
            x = self.prefilter(x)
            P = self.tone.params(fmap.float(), g.float())
            tone = self.tone.apply(x.float(), box.float(), *P)
        xt = torch.cat([x, tone.to(x.dtype)], 1)
        xp = F.pad(xt, (0, pw, 0, ph), mode="reflect") if (ph or pw) else xt
        res = self.tex(xp[:, :3], xp[:, 3:], g)[..., :H, :W]
        out = tone + res.float()
        return (out, tone) if return_tone else out
