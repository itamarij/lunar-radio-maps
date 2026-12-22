"""U-Net that predicts a correction on top of a base map, with optional attention.

    prediction (dB) = base + 10 * net(inputs)

The base is the LOS formula's map (residual mode) or a constant per band. The
last convolution starts at zero, so an untrained network outputs exactly the
base. It has no activation, so corrections can be negative.

widths sets the channels per level directly. The residual study (Dec 11 2026) found about 75% of
the physics' remaining error at scales of 4 px or less, so wide early levels and a light bottom
spend parameters where the error is.

Attention blocks can be added at the small grid sizes (e.g. 16x16 and 8x8).
Each one also starts as an exact pass-through, so a hybrid model begins
identical to the plain U-Net and only uses attention where training finds it
helps.
"""

import math

import torch
import torch.nn as nn


def conv_block(c_in, c_out):
    """Two 3x3 convolutions, each followed by batch norm and ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class FiLMConv(nn.Module):
    """conv_block with a per-channel scale and shift from a conditioning vector after the second batch
    norm (FiLM). The modulation starts at zero, so the block starts as the plain conv_block."""

    def __init__(self, c_in, c_out, cond_dim):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                               nn.ReLU(inplace=True), nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                               nn.BatchNorm2d(c_out))
        self.film = nn.Linear(cond_dim, 2 * c_out)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, cond):
        scale, shift = self.film(cond)[:, :, None, None].chunk(2, 1)
        return torch.relu(self.a(x) * (1 + scale) + shift)


class ResBlock(nn.Module):
    """Pre-norm residual block (GroupNorm, GELU, 3x3 conv, twice) with a 1x1 skip when widths differ."""

    def __init__(self, c_in, c_out):
        super().__init__()
        g = lambda c: nn.GroupNorm(math.gcd(c, 8), c)
        self.body = nn.Sequential(g(c_in), nn.GELU(), nn.Conv2d(c_in, c_out, 3, padding=1),
                                  g(c_out), nn.GELU(), nn.Conv2d(c_out, c_out, 3, padding=1))
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return self.skip(x) + self.body(x)


class ConvNeXtBlock(nn.Module):
    """1x1 projection when widths differ, then two ConvNeXt blocks: depthwise 7x7, GroupNorm(1) (layer norm
    over channels and space), 1x1 to 4x, GELU, 1x1 back, residual."""

    def __init__(self, c_in, c_out, n=2):
        super().__init__()
        self.proj = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(c_out, c_out, 7, padding=3, groups=c_out),
                                                   nn.GroupNorm(1, c_out), nn.Conv2d(c_out, 4 * c_out, 1),
                                                   nn.GELU(), nn.Conv2d(4 * c_out, c_out, 1)) for _ in range(n)])

    def forward(self, x):
        x = self.proj(x)
        for b in self.blocks:
            x = x + b(x)
        return x


class AttentionBlock(nn.Module):
    """A transformer block over every cell of a small (size x size) feature map."""

    def __init__(self, channels, size, heads=8, mlp_ratio=4):
        super().__init__()
        self.size = size
        self.pos = nn.Parameter(torch.randn(1, size * size, channels) * 0.02)   # where each cell is
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(nn.Linear(channels, mlp_ratio * channels), nn.GELU(),
                                 nn.Linear(mlp_ratio * channels, channels))
        # Zero the two output layers: at the start each branch adds 0, so the block is a pass-through.
        for layer in (self.attn.out_proj, self.mlp[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        if h != self.size or w != self.size:
            raise ValueError(f"attention block built for {self.size}x{self.size}, got {h}x{w}")
        t = x.flatten(2).transpose(1, 2)                        # (B, cells, C): one token per cell
        q = self.norm1(t + self.pos)
        t = t + self.attn(q, q, q, need_weights=False)[0]       # every cell looks at every other cell
        t = t + self.mlp(self.norm2(t))                          # then each cell is updated on its own
        return t.transpose(1, 2).reshape(b, c, h, w)


class MaxBlurPool(nn.Module):
    """Anti-aliased 2x downsampling (Zhang 2019): max over 2x2 at stride 1, then a [1 2 1] blur at stride 2."""

    def __init__(self):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0])
        self.register_buffer("k", (k[:, None] * k[None, :] / 16)[None, None])

    def forward(self, x):
        x = nn.functional.max_pool2d(nn.functional.pad(x, (0, 1, 0, 1), mode="replicate"), 2, stride=1)
        c = x.shape[1]
        return nn.functional.conv2d(nn.functional.pad(x, (1, 1, 1, 1), mode="replicate"),
                                    self.k.expand(c, 1, 3, 3), stride=2, groups=c)


class ASPP(nn.Module):
    """Multi-scale context at the bottom of the U-Net (DeepLab ASPP, as in SIP2Net / PMNet): parallel 3x3
    convolutions at several dilations plus a whole-map average, projected back and added to the input.
    The projection starts at zero, so the block starts as a pass-through."""

    def __init__(self, channels, rates=(1, 2, 4)):
        super().__init__()
        self.branches = nn.ModuleList([nn.Sequential(nn.Conv2d(channels, channels, 3, padding=r, dilation=r,
                                                               bias=False), nn.BatchNorm2d(channels), nn.ReLU())
                                       for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1), nn.ReLU())
        self.proj = nn.Conv2d(channels * (len(rates) + 1), channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        g = self.pool(x).expand_as(x)
        return x + self.proj(torch.cat([b(x) for b in self.branches] + [g], dim=1))


class UNet(nn.Module):
    def __init__(self, in_channels, out_channels=2, width=16, depth=5, grid=256,
                 attention=(), attention_blocks=2, widths=None, smooth=False, aspp=False,
                 block="conv", down="pool", film=None, mix=None):
        """widths: channels per level, from full resolution down (overrides width and depth).
        The default doubles from width up to 16x width over depth + 1 levels.
        smooth: anti-aliased downsampling and bilinear upsampling + 3x3 conv, instead of max pooling
        and 2x2 transposed convolutions (both of which shift unevenly with the input).
        aspp: an ASPP block after the deepest encoder level.
        Optional blocks (attention, ASPP) start as pass-throughs and draw their random init from a forked
        generator, so with the same seed the rest of the network, and the data order, match the plain U-Net:
        a run with and without them can be compared seed for seed.
        block: conv (default), res (pre-norm GroupNorm residual blocks) or convnext.
        down: pool (max pooling, default) or conv (a learned 2x2 stride-2 convolution per level).
        film: (channel, mean, std): condition every conv block on the scalar in that input channel (its
            value at pixel 0,0, unstandardized), through Fourier features and an MLP, as FiLM.
        mix: (channel, mean, std): two output heads, mixed per pixel by that input channel (unstandardized,
            clipped to [0, 1]; e.g. the lit fraction): out = lit * head_a + (1 - lit) * head_b."""
        super().__init__()
        if widths:
            ch = list(widths)
            depth = len(ch) - 1
        else:
            ch = [width * 2 ** min(i, 4) for i in range(depth + 1)]   # 16, 32, 64, 128, 256, 256
        self.film_spec, self.mix_spec = film, mix
        if film is not None:
            assert block == "conv", "film is built on the conv blocks"
            with torch.random.fork_rng(devices=[]):
                self.cond = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 64))
            make = lambda a, b: FiLMConv(a, b, 64)
        else:
            make = {"conv": conv_block, "res": ResBlock, "convnext": ConvNeXtBlock}[block]
        self.down = nn.ModuleList([make(in_channels, ch[0])] + [make(ch[i], ch[i + 1]) for i in range(depth)])
        # attention sizes -> encoder levels (level i works on a grid of grid / 2^i)
        self.attn = nn.ModuleDict()
        with torch.random.fork_rng(devices=[]):
            for size in attention:
                level = int(round(math.log2(grid / size)))
                if grid >> level != size or not 1 <= level <= depth:
                    raise ValueError(f"no encoder level has a {size}x{size} grid")
                self.attn[str(level)] = nn.Sequential(*[AttentionBlock(ch[level], size)
                                                        for _ in range(attention_blocks)])
            self.aspp = ASPP(ch[depth]) if aspp else None
        if smooth:
            self.pool = MaxBlurPool()
            self.up = nn.ModuleList([nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                                   nn.Conv2d(ch[i + 1], ch[i], 3, padding=1)) for i in range(depth)])
        else:
            self.pool = nn.MaxPool2d(2)
            self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.convdown = nn.ModuleList([nn.Conv2d(ch[i], ch[i], 2, stride=2) for i in range(depth)]) \
            if down == "conv" else None
        self.dec = nn.ModuleList([make(2 * ch[i], ch[i]) for i in range(depth)])
        self.out = nn.Conv2d(ch[0], out_channels * (2 if mix is not None else 1), 1)   # no ReLU, any sign
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        inp = x
        cond = None
        if self.film_spec is not None:
            c, mean, std = self.film_spec
            v = (x[:, c, 0, 0] * std + mean)[:, None]
            f = 2 ** torch.arange(8, device=x.device, dtype=x.dtype) * math.pi / 8
            cond = self.cond(torch.cat([torch.sin((v - mean) * f), torch.cos((v - mean) * f)], 1))
        run = (lambda b, t: b(t, cond)) if cond is not None else (lambda b, t: b(t))
        skips = []
        for i, block in enumerate(self.down):
            if i > 0:
                x = self.convdown[i - 1](x) if self.convdown is not None else self.pool(x)
            x = run(block, x)
            if str(i) in self.attn:
                x = self.attn[str(i)](x)
            if i == len(self.down) - 1 and self.aspp is not None:
                x = self.aspp(x)
            skips.append(x)
        for i in reversed(range(len(self.up))):
            x = run(self.dec[i], torch.cat([self.up[i](x), skips[i]], dim=1))
        out = self.out(x)
        if self.mix_spec is not None:
            c, mean, std = self.mix_spec
            lit = (inp[:, c:c + 1] * std + mean).clamp(0, 1)
            a, b = out.chunk(2, 1)
            out = lit * a + (1 - lit) * b
        return out


def n_params(model):
    return sum(p.numel() for p in model.parameters())
