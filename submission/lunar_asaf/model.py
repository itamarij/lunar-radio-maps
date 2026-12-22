"""U-Net with a global transformer at a 64 x 64 token grid.

    input features (C, 256, 256)
      stem       256 x 256, ch[0]       conv res blocks         -> skip0
      down 1     128 x 128, ch[1]                                -> skip1
      down 2      64 x  64, ch[2]                                -> skip2
      tokens     64 x 64 = 4096 tokens of width `dim`
      transformer: `depth` blocks of full self-attention with 2D rotary position
                   encoding, conditioned on TX height via adaptive LayerNorm
      up 2 / up 1 / head with skip connections back to 256 x 256
    output (2, 256, 256): pathloss for 415 MHz and 5.8 GHz

Both bands are predicted together from shared features. Each token covers
4 x 4 m, so attention can relate any two places on the tile (a ridge and the
shadow it casts, a slope that reflects towards a receiver) in one step, while
the convolutional path and skips keep 1 m detail at shadow edges.

`token_stride` = 4 gives 64 x 64 tokens; 2 gives 128 x 128 (16k tokens, much
heavier) and 8 gives 32 x 32.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class FiLM(nn.Module):
    """Per-channel scale and shift from the conditioning vector, starting at identity."""

    def __init__(self, cond_dim, ch):
        super().__init__()
        self.lin = nn.Linear(cond_dim, 2 * ch)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x, cond):
        scale, shift = self.lin(cond)[:, :, None, None].chunk(2, 1)
        return x * (1 + scale) + shift


class ResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.n1 = nn.GroupNorm(min(32, cin // 4), cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(min(32, cout // 4), cout)
        self.film = FiLM(cond_dim, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = self.c1(F.gelu(self.n1(x)))
        h = self.film(self.n2(h), cond)
        h = self.c2(F.gelu(h))
        return self.skip(x) + h


class Stage(nn.Module):
    def __init__(self, cin, cout, n, cond_dim):
        super().__init__()
        self.blocks = nn.ModuleList([ResBlock(cin if i == 0 else cout, cout, cond_dim) for i in range(n)])
        self.grad_ckpt = False

    def forward(self, x, cond):
        for b in self.blocks:
            if self.grad_ckpt and self.training:
                x = checkpoint(b, x, cond, use_reentrant=False)
            else:
                x = b(x, cond)
        return x


# ---------------------------------------------------------------------------
# transformer

def rope_2d(h, w, head_dim, device, base=100.0):
    """cos/sin tables (h*w, head_dim/2) for 2D rotary encoding: half the pairs
    rotate with the row, half with the column."""
    assert head_dim % 4 == 0
    q = head_dim // 4
    freqs = base ** (-torch.arange(q, device=device, dtype=torch.float32) / q)
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    ang = torch.cat([ys.reshape(-1, 1) * freqs, xs.reshape(-1, 1) * freqs], 1)   # (N, head_dim/2)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x (B, heads, N, head_dim); rotates consecutive pairs."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Block(nn.Module):
    """Pre-norm transformer block; adaLN-Zero conditioning (as in DiT)."""

    def __init__(self, dim, heads, cond_dim, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.ada = nn.Linear(cond_dim, 6 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)
        self.drop_path = drop_path

    def _dp(self, x):
        if not self.training or self.drop_path == 0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) >= self.drop_path
        return x * keep / (1 - self.drop_path)

    def forward(self, x, cond, cos, sin):
        B, N, D = x.shape
        s1, b1, g1, s2, b2, g2 = self.ada(cond)[:, None].chunk(6, -1)
        h = self.n1(x) * (1 + s1) + b1
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self._dp(g1 * self.proj(a))
        h = self.n2(x) * (1 + s2) + b2
        x = x + self._dp(g2 * self.mlp(h))
        return x


# ---------------------------------------------------------------------------

class PathlossTransformerUNet(nn.Module):
    def __init__(self, in_ch, ch=(64, 128, 256), blocks=(2, 2, 2), dim=384, depth=8, heads=8,
                 token_stride=4, drop_path=0.1, cond_dim=128, out_ch=2, rope_base=100.0, grid=256,
                 token_grid=None):
        super().__init__()
        assert token_stride in (2, 4, 8)
        assert token_grid is None or token_stride in (2, 4), "token_grid resamples the stride-2 or stride-4 map"
        self.config = dict(in_ch=in_ch, ch=tuple(ch), blocks=tuple(blocks), dim=dim, depth=depth,
                           heads=heads, token_stride=token_stride, drop_path=drop_path,
                           cond_dim=cond_dim, out_ch=out_ch, rope_base=rope_base, grid=grid,
                           token_grid=token_grid)
        # token_grid: run attention on a G x G grid resampled from the stride-`token_stride` feature
        # map (bilinear), so the token count need not divide the map; None = one token per cell
        self.token_grid = token_grid
        c0, c1, c2 = ch
        # conditioning: TX height above ground (m), Fourier-embedded
        self.cond = nn.Sequential(nn.Linear(16, cond_dim), nn.GELU(), nn.Linear(cond_dim, cond_dim))

        self.stem = nn.Conv2d(in_ch, c0, 3, padding=1, padding_mode="replicate")
        self.enc0 = Stage(c0, c0, blocks[0], cond_dim)
        self.down1 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)
        self.enc1 = Stage(c1, c1, blocks[1], cond_dim)
        self.down2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = Stage(c2, c2, blocks[2], cond_dim)
        # optional extra stride so the token grid is coarser than 64 x 64 (or finer: stride 2 uses enc1)
        self.token_stride = token_stride
        tok_in = c1 if token_stride == 2 else c2
        self.to_tok = (nn.Conv2d(tok_in, dim, 2, stride=2) if token_stride == 8
                       else nn.Conv2d(tok_in, dim, 1))
        self.blocks = nn.ModuleList([
            Block(dim, heads, cond_dim, drop_path=drop_path * i / max(1, depth - 1)) for i in range(depth)])
        self.tok_norm = nn.LayerNorm(dim)
        self.from_tok = (nn.ConvTranspose2d(dim, tok_in, 2, stride=2) if token_stride == 8
                         else nn.Conv2d(dim, tok_in, 1))

        self.dec2 = Stage(2 * c2, c2, blocks[2], cond_dim)
        self.up2 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = Stage(2 * c1, c1, blocks[1], cond_dim)
        self.up1 = nn.ConvTranspose2d(c1, c0, 2, stride=2)
        self.dec0 = Stage(2 * c0, c0, blocks[0], cond_dim)
        self.head = nn.Sequential(nn.GroupNorm(min(32, c0 // 4), c0), nn.GELU(), nn.Conv2d(c0, out_ch, 1))
        # plain linear read-out next to the normalized head, so absolute values can pass straight through
        self.direct = nn.Conv2d(c0, out_ch, 1)
        # rotary tables depend only on the token grid size, so they are fixed buffers
        g = token_grid or grid // token_stride
        cos, sin = rope_2d(g, g, dim // heads, "cpu", rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.grad_ckpt = False

    def set_grad_ckpt(self, on=True):
        """Recompute activations in the backward pass (less memory, ~25% more compute)."""
        self.grad_ckpt = on
        for m in self.modules():
            if isinstance(m, Stage):
                m.grad_ckpt = on

    def _embed_cond(self, tx_agl):
        freqs = 2 ** torch.arange(8, device=tx_agl.device, dtype=torch.float32) * math.pi / 8
        a = (tx_agl.float()[:, None] - 2.5) * freqs
        return self.cond(torch.cat([a.sin(), a.cos()], 1))

    def _transformer(self, x, cond):
        t = self.to_tok(x)
        hx, wx = t.shape[-2:]
        if self.token_grid:   # float32: bilinear backward uses atomic adds, very slow in bfloat16
            t = F.interpolate(t.float(), size=(self.token_grid, self.token_grid), mode="bilinear",
                              align_corners=False, antialias=True).to(t.dtype)
        B, D, h, w = t.shape
        assert h * w == self.rope_cos.shape[0], f"token grid {h}x{w} does not match grid={self.config['grid']}"
        cos, sin = self.rope_cos, self.rope_sin
        t = t.flatten(2).transpose(1, 2)
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                t = checkpoint(blk, t, cond, cos, sin, use_reentrant=False)
            else:
                t = blk(t, cond, cos, sin)
        t = self.tok_norm(t).transpose(1, 2).reshape(B, D, h, w)
        if self.token_grid:
            t = F.interpolate(t.float(), size=(hx, wx), mode="bilinear", align_corners=False).to(t.dtype)
        return x + self.from_tok(t)

    # hooks for the variants below
    def _prepare(self, x):
        """(input to the stem, extra context for _fuse_dec0)"""
        return x, None

    def _fuse_dec0(self, d0, ctx):
        return d0

    def _extra_out(self, d0, x):
        """Additional output term; zero in the base model."""
        return 0

    def zero_init_modules(self):
        """Modules that must output zero for the hand-set (formula) init to be exact."""
        return []

    def forward(self, x, tx_agl):
        cond = self._embed_cond(tx_agl)
        x_stem, ctx = self._prepare(x)
        s0 = self.enc0(self.stem(x_stem), cond)
        s1 = self.enc1(self.down1(s0), cond)
        if self.token_stride == 2:
            s1 = self._transformer(s1, cond)
        s2 = self.enc2(self.down2(s1), cond)
        b = s2 if self.token_stride == 2 else self._transformer(s2, cond)
        d2 = self.dec2(torch.cat([b, s2], 1), cond)
        d1 = self.dec1(torch.cat([self.up2(d2), s1], 1), cond)
        d0 = self.dec0(torch.cat([self.up1(d1), s0], 1), cond)
        d0 = self._fuse_dec0(d0, ctx)
        return self.head(d0) + self.direct(d0) + self._extra_out(d0, x)


# ---------------------------------------------------------------------------
# variant 1: polar (ray) branch

class PolarConvBlock(nn.Module):
    """Residual conv on (B, C, angle, radius): circular in angle, zero-padded in radius."""

    def __init__(self, ch, k_angle=3, k_radius=5):
        super().__init__()
        self.n = nn.GroupNorm(min(32, ch // 4), ch)
        self.c = nn.Conv2d(ch, ch, (k_angle, k_radius))
        self.pa, self.pr = k_angle // 2, k_radius // 2

    def forward(self, x):
        h = F.gelu(self.n(x))
        h = F.pad(h, (0, 0, self.pa, self.pa), mode="circular")
        h = F.pad(h, (self.pr, self.pr, 0, 0))
        return x + self.c(h)


class RayBlock(nn.Module):
    """Transformer block along one ray, causal: a point attends only to points
    at the same or smaller distance from the TX (the path the signal took)."""

    def __init__(self, dim, heads, mlp_ratio=2.0):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        N, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(N, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(N, L, D)
        x = x + self.proj(a)
        return x + self.mlp(self.n2(x))


class PolarBranchTransformerUNet(PathlossTransformerUNet):
    """PathlossTransformerUNet plus a polar ray branch.

    The input features are resampled around the TX onto `polar_angles` rays x
    `polar_radii` radii (row a = one ray, column j = distance from the TX),
    processed by circular/radial convs and causal attention along each ray,
    then sampled back onto the 256 x 256 grid. The result is (1) concatenated
    to the stem input, so the grid encoder and global transformer see it, and
    (2) added at full resolution before the output head through a 1x1 conv
    that starts at zero.

    The TX position comes from the tx_onehot input channel, so the branch
    follows the flips/rotations used in augmentation and test-time averaging.
    polar_angles is a multiple of 8 so those transforms map the angle grid
    onto itself.
    """

    def __init__(self, in_ch, tx_channel, polar_angles=512, polar_radii=256, polar_dim=64,
                 polar_conv=2, polar_attn=3, polar_heads=4, polar_out=16, **kw):
        super().__init__(in_ch, **kw)
        assert polar_angles % 8 == 0
        self.config.update(tx_channel=tx_channel, polar_angles=polar_angles, polar_radii=polar_radii,
                           polar_dim=polar_dim, polar_conv=polar_conv, polar_attn=polar_attn,
                           polar_heads=polar_heads, polar_out=polar_out)
        c0 = self.config["ch"][0]
        grid = self.config["grid"]
        self.tx_channel = tx_channel
        self.A, self.R = polar_angles, polar_radii
        self.rmax = math.sqrt(2) * (grid - 1)                     # farthest any pixel can be from the TX
        self.polar_in = nn.Conv2d(in_ch + 2, polar_dim, 1)         # + inside-map flag + radius
        self.polar_convs = nn.ModuleList([PolarConvBlock(polar_dim) for _ in range(polar_conv)])
        self.radius_emb = nn.Parameter(torch.randn(polar_radii, polar_dim) * 0.02)
        self.ray_blocks = nn.ModuleList([RayBlock(polar_dim, polar_heads) for _ in range(polar_attn)])
        self.ray_norm = nn.LayerNorm(polar_dim)
        self.polar_proj = nn.Conv2d(polar_dim, polar_out, 1)
        self.stem = nn.Conv2d(in_ch + polar_out, c0, 3, padding=1, padding_mode="replicate")
        self.polar_to_dec = nn.Conv2d(polar_out, c0, 1)
        nn.init.zeros_(self.polar_to_dec.weight)
        nn.init.zeros_(self.polar_to_dec.bias)
        theta = torch.arange(polar_angles, dtype=torch.float32) * (2 * math.pi / polar_angles)
        self.register_buffer("cos_t", theta.cos(), persistent=False)
        self.register_buffer("sin_t", theta.sin(), persistent=False)
        self.register_buffer("rho", torch.linspace(0, self.rmax, polar_radii), persistent=False)

    def zero_init_modules(self):
        return [self.polar_to_dec]

    @torch.no_grad()
    def disable_branch(self):
        """Cut both connections from the polar branch (stem input channels and polar_to_dec), so
        the output is exactly what the rest of the network computes on its own."""
        self.stem.weight[:, self.config["in_ch"]:] = 0
        self.polar_to_dec.weight.zero_()
        self.polar_to_dec.bias.zero_()

    # --- training only the branch against the frozen base model ------------------------
    def _branch_parts(self):
        return [self.polar_in, self.polar_convs, self.ray_blocks, self.ray_norm, self.polar_proj,
                self.polar_to_dec]

    def freeze_base(self):
        """Train only the polar branch. Its output then reaches the model only through
        polar_to_dec (the stem path is cut with detach), so no gradient flows through the
        base network, and the base runs in eval mode (no drop-path), which makes the branch
        learn to correct the base model's actual predictions."""
        self.frozen_base = True
        self.requires_grad_(False)
        for m in self._branch_parts():
            m.requires_grad_(True)
        self.radius_emb.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if mode and getattr(self, "frozen_base", False):
            branch = set()
            for m in self._branch_parts():
                branch.update(m.modules())
            for m in self.modules():
                if m is not self and m not in branch:
                    m.training = False
        return self

    def _tx_rc(self, x):
        W = x.shape[-1]
        idx = x[:, self.tx_channel].flatten(1).argmax(1)
        return (idx // W).float(), (idx % W).float()

    def _to_polar(self, x, r0, c0):
        B, C, H, W = x.shape
        rows = r0[:, None, None] + self.rho[None, None] * self.cos_t[None, :, None]     # (B, A, R)
        cols = c0[:, None, None] + self.rho[None, None] * self.sin_t[None, :, None]
        g = torch.stack([cols / (W - 1) * 2 - 1, rows / (H - 1) * 2 - 1], -1)
        p = F.grid_sample(x.float(), g, mode="bilinear", padding_mode="zeros", align_corners=True)
        inside = ((rows >= 0) & (rows <= H - 1) & (cols >= 0) & (cols <= W - 1)).float()[:, None]
        rho = (self.rho / self.rmax)[None, None, None].expand(B, 1, self.A, self.R)
        return torch.cat([p, inside, rho], 1)

    def _from_polar(self, f, r0, c0, H, W):
        f = torch.cat([f, f[:, :, :1]], 2)                         # wrap the angle: row A == row 0
        dev = f.device
        dr = torch.arange(H, device=dev, dtype=torch.float32)[None, :, None] - r0[:, None, None]
        dc = torch.arange(W, device=dev, dtype=torch.float32)[None, None, :] - c0[:, None, None]
        rho = torch.hypot(dr, dc)
        theta = torch.remainder(torch.atan2(dc, dr), 2 * math.pi)
        a = theta / (2 * math.pi)                                  # 0..1 over rows 0..A
        j = rho / self.rmax                                        # 0..1 over columns 0..R-1
        g = torch.stack([j * 2 - 1, a * 2 - 1], -1)
        return F.grid_sample(f.float(), g, mode="bilinear", padding_mode="border", align_corners=True)

    def _polar_branch(self, x):
        B, C, H, W = x.shape
        r0, c0 = self._tx_rc(x)
        p = self.polar_in(self._to_polar(x, r0, c0).to(x.dtype))
        for blk in self.polar_convs:
            p = checkpoint(blk, p, use_reentrant=False) if self.grad_ckpt and self.training else blk(p)
        D = p.shape[1]
        seq = p.permute(0, 2, 3, 1).reshape(B * self.A, self.R, D) + self.radius_emb
        for blk in self.ray_blocks:
            seq = checkpoint(blk, seq, use_reentrant=False) if self.grad_ckpt and self.training else blk(seq)
        p = self.ray_norm(seq).reshape(B, self.A, self.R, D).permute(0, 3, 1, 2)
        p = self.polar_proj(p)
        return self._from_polar(p, r0, c0, H, W).to(x.dtype)

    def _prepare(self, x):
        g = self._polar_branch(x)
        g_stem = g.detach() if getattr(self, "frozen_base", False) else g
        return torch.cat([x, g_stem], 1), g

    def _fuse_dec0(self, d0, ctx):
        return d0 + self.polar_to_dec(ctx)


# ---------------------------------------------------------------------------
# variant 2: per-pixel MLP head

class MLPHeadTransformerUNet(PathlossTransformerUNet):
    """PathlossTransformerUNet with an extra per-pixel MLP head (1x1 convs, i.e.
    dense layers applied at every pixel) over the decoder features and the raw
    input features, so the last layers can weigh the physics inputs against the
    learned features pixel by pixel. Its output is added to the base model's
    head and linear read-out; its last layer starts at zero."""

    def __init__(self, in_ch, mlp_hidden=128, mlp_layers=2, **kw):
        super().__init__(in_ch, **kw)
        self.config.update(mlp_hidden=mlp_hidden, mlp_layers=mlp_layers)
        c0, out_ch = self.config["ch"][0], self.config["out_ch"]
        self.mlp_norm = nn.GroupNorm(min(32, c0 // 4), c0)
        layers, cin = [], c0 + in_ch
        for _ in range(mlp_layers):
            layers += [nn.Conv2d(cin, mlp_hidden, 1), nn.GELU()]
            cin = mlp_hidden
        layers.append(nn.Conv2d(cin, out_ch, 1))
        self.mlp_head = nn.Sequential(*layers)
        nn.init.zeros_(self.mlp_head[-1].weight)
        nn.init.zeros_(self.mlp_head[-1].bias)

    def zero_init_modules(self):
        return [self.mlp_head[-1]]

    def _extra_out(self, d0, x):
        return self.mlp_head(torch.cat([self.mlp_norm(d0), x], 1))


# ---------------------------------------------------------------------------
# TransUNet (Chen et al. 2021), R50-ViT-B/16 hybrid, for architecture comparison

class StdConv2d(nn.Conv2d):
    """Conv with weight standardization, as in the BiT / ViT-hybrid ResNet."""

    def forward(self, x):
        w = self.weight
        v, m = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-5)
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


class R50Bottleneck(nn.Module):
    def __init__(self, cin, cout, cmid, stride=1):
        super().__init__()
        self.gn1, self.conv1 = nn.GroupNorm(32, cmid, eps=1e-6), StdConv2d(cin, cmid, 1, bias=False)
        self.gn2, self.conv2 = nn.GroupNorm(32, cmid, eps=1e-6), StdConv2d(cmid, cmid, 3, stride, 1, bias=False)
        self.gn3, self.conv3 = nn.GroupNorm(32, cout, eps=1e-6), StdConv2d(cmid, cout, 1, bias=False)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(StdConv2d(cin, cout, 1, stride, bias=False), nn.GroupNorm(cout, cout))

    def forward(self, x):
        res = x if self.down is None else self.down(x)
        y = F.relu(self.gn1(self.conv1(x)))
        y = F.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))
        return F.relu(res + y)


class ViTBlock(nn.Module):
    def __init__(self, dim, heads, mlp_dim, dropout):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(mlp_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(a)
        return x + self.mlp(self.n2(x))


def _conv_bn_relu(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class TransUNet(nn.Module):
    """TransUNet R50-ViT-B/16 trained from scratch, adapted only at the ends:
    the first conv takes our input channels plus a constant TX-height channel
    (TransUNet has no conditioning input), and the head outputs the two bands.

    Encoder: ResNet-50 root + 3 stages (3, 4, 9 bottlenecks) to 1/16 resolution,
    ViT-B (12 layers, 768 wide, 12 heads, MLP 3072) on the 16 x 16 feature map.
    Decoder: cascaded upsampler, 4 blocks (bilinear x2, concat skip at 1/8, 1/4,
    1/2, two conv-BN-ReLU), channels 256/128/64/16, then a 3x3 conv head.
    """

    def __init__(self, in_ch, out_ch=2, units=(3, 4, 9), width=64, hidden=768, depth=12, heads=12,
                 mlp_dim=3072, dropout=0.1, dec_ch=(256, 128, 64, 16), grid=256, token_stride=16):
        super().__init__()
        assert token_stride == 16, "TransUNet's ViT runs on the 1/16 feature map"
        self.config = dict(in_ch=in_ch, out_ch=out_ch, units=tuple(units), width=width, hidden=hidden,
                           depth=depth, heads=heads, mlp_dim=mlp_dim, dropout=dropout, dec_ch=tuple(dec_ch),
                           grid=grid, token_stride=16)
        w = width
        self.root = nn.Sequential(StdConv2d(in_ch + 1, w, 7, 2, 3, bias=False), nn.GroupNorm(32, w, eps=1e-6),
                                  nn.ReLU(inplace=True))
        self.stage1 = nn.Sequential(*[R50Bottleneck(w if i == 0 else 4 * w, 4 * w, w) for i in range(units[0])])
        self.stage2 = nn.Sequential(*[R50Bottleneck(4 * w if i == 0 else 8 * w, 8 * w, 2 * w, 2 if i == 0 else 1)
                                      for i in range(units[1])])
        self.stage3 = nn.Sequential(*[R50Bottleneck(8 * w if i == 0 else 16 * w, 16 * w, 4 * w, 2 if i == 0 else 1)
                                      for i in range(units[2])])
        n_tok = (grid // 16) ** 2
        self.patch = nn.Conv2d(16 * w, hidden, 1)
        self.pos = nn.Parameter(torch.zeros(1, n_tok, hidden))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.vit = nn.ModuleList([ViTBlock(hidden, heads, mlp_dim, dropout) for _ in range(depth)])
        self.vit_norm = nn.LayerNorm(hidden, eps=1e-6)
        self.conv_more = _conv_bn_relu(hidden, 512)
        skips = (8 * w, 4 * w, w, 0)                               # 1/8, 1/4, 1/2, none
        cin = (512,) + tuple(dec_ch[:-1])
        self.dec = nn.ModuleList([nn.Sequential(_conv_bn_relu(ci + sk, co), _conv_bn_relu(co, co))
                                  for ci, sk, co in zip(cin, skips, dec_ch)])
        self.head = nn.Conv2d(dec_ch[-1], out_ch, 3, padding=1)
        self.grad_ckpt = False

    def set_grad_ckpt(self, on=True):
        self.grad_ckpt = on

    def zero_init_modules(self):
        return []

    def forward(self, x, tx_agl):
        B, _, H, W = x.shape
        agl = (tx_agl.to(x.dtype) - 2.5)[:, None, None, None].expand(B, 1, H, W)
        r = self.root(torch.cat([x, agl], 1))                     # 1/2, w
        s1 = self.stage1(F.max_pool2d(r, 3, 2, 1))                  # 1/4, 4w
        s2 = self.stage2(s1)                                        # 1/8, 8w
        s3 = self.stage3(s2)                                        # 1/16, 16w
        t = self.patch(s3)
        h, w_ = t.shape[-2:]
        t = self.drop(t.flatten(2).transpose(1, 2) + self.pos)
        for blk in self.vit:
            t = checkpoint(blk, t, use_reentrant=False) if self.grad_ckpt and self.training else blk(t)
        y = self.conv_more(self.vit_norm(t).transpose(1, 2).reshape(B, -1, h, w_))
        for blk, skip in zip(self.dec, (s2, s1, r, None)):
            # in float32: the CUDA backward of bilinear upsampling uses atomic adds, which are very
            # slow in bfloat16
            y = F.interpolate(y.float(), scale_factor=2, mode="bilinear", align_corners=True).to(y.dtype)
            if skip is not None:
                y = torch.cat([y, skip], 1)
            y = blk(y)
        return self.head(y)


# ---------------------------------------------------------------------------
# PMNet (Lee & Molisch; ICASSP 2023 pathloss challenge winner), output stride 8, following the
# pmnet_v3.py used in RadioLunaDiff: ResNet bottleneck encoder (3, 3, 27, 3) with dilation,
# ASPP (rates 6, 12, 18 + image pooling), conv / transposed-conv decoder with skips.

class _PMConvBnReLU(nn.Sequential):
    def __init__(self, cin, cout, k, stride, pad, dil, relu=True):
        super().__init__()
        self.add_module("conv", nn.Conv2d(cin, cout, k, stride, pad, dil, bias=False))
        self.add_module("bn", nn.BatchNorm2d(cout, eps=1e-5, momentum=1 - 0.999))
        if relu:
            self.add_module("relu", nn.ReLU())


class _PMBottleneck(nn.Module):
    def __init__(self, cin, cout, stride, dil, downsample):
        super().__init__()
        mid = cout // 4
        self.reduce = _PMConvBnReLU(cin, mid, 1, stride, 0, 1)
        self.conv3x3 = _PMConvBnReLU(mid, mid, 3, 1, dil, dil)
        self.increase = _PMConvBnReLU(mid, cout, 1, 1, 0, 1, relu=False)
        self.shortcut = _PMConvBnReLU(cin, cout, 1, stride, 0, 1, relu=False) if downsample else nn.Identity()

    def forward(self, x):
        return F.relu(self.increase(self.conv3x3(self.reduce(x))) + self.shortcut(x))


def _pm_res_layer(n, cin, cout, stride, dil, multi_grids=None):
    multi_grids = multi_grids or [1] * n
    return nn.Sequential(*[_PMBottleneck(cin if i == 0 else cout, cout, stride if i == 0 else 1,
                                         dil * multi_grids[i], i == 0) for i in range(n)])


class _PMImagePool(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = _PMConvBnReLU(cin, cout, 1, 1, 0, 1)

    def forward(self, x):
        h = self.conv(F.adaptive_avg_pool2d(x, 1))
        return h.expand(-1, -1, *x.shape[-2:])        # bilinear upsampling of a 1x1 map = broadcast


class _PMASPP(nn.Module):
    def __init__(self, cin, cout, rates):
        super().__init__()
        self.stages = nn.ModuleList([_PMConvBnReLU(cin, cout, 1, 1, 0, 1)] +
                                    [_PMConvBnReLU(cin, cout, 3, 1, r, r) for r in rates] +
                                    [_PMImagePool(cin, cout)])

    def forward(self, x):
        return torch.cat([st(x) for st in self.stages], 1)


def _pm_conru(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True))


def _pm_conrut(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 3, stride=2, padding=1), nn.ReLU(inplace=True))


class PMNet(nn.Module):
    """PMNet as in pmnet_v3.py (output stride 8), adapted only at the ends: the input is our
    feature channels plus a constant TX-height channel, and the last conv outputs both bands."""

    def __init__(self, in_ch, out_ch=2, n_blocks=(3, 3, 27, 3), atrous_rates=(6, 12, 18),
                 multi_grids=(1, 2, 4), width=64, grid=256, token_stride=8):
        super().__init__()
        self.config = dict(in_ch=in_ch, out_ch=out_ch, n_blocks=tuple(n_blocks), atrous_rates=tuple(atrous_rates),
                           multi_grids=tuple(multi_grids), width=width, grid=grid, token_stride=token_stride)
        c = [width * 2 ** p for p in range(6)]                        # 64, 128, 256, 512, 1024, 2048
        cin = in_ch + 1
        s, d = (1, 2, 1, 1), (1, 1, 2, 4)                              # output stride 8
        self.layer1 = nn.Sequential(_PMConvBnReLU(cin, c[0], 7, 2, 3, 1),
                                    nn.MaxPool2d(kernel_size=3, stride=2, padding=1, ceil_mode=True))
        self.layer2 = _pm_res_layer(n_blocks[0], c[0], c[2], s[0], d[0])
        self.reduce = _PMConvBnReLU(c[2], c[2], 1, 1, 0, 1)
        self.layer3 = _pm_res_layer(n_blocks[1], c[2], c[3], s[1], d[1])
        self.layer4 = _pm_res_layer(n_blocks[2], c[3], c[3], s[2], d[2])
        self.layer5 = _pm_res_layer(n_blocks[3], c[3], c[4], s[3], d[3], list(multi_grids))
        self.aspp = _PMASPP(c[4], 256, atrous_rates)
        self.fc1 = _PMConvBnReLU(256 * (len(atrous_rates) + 2), 512, 1, 1, 0, 1)
        # (at width 64 these are exactly the original 512+512, 512+512, 256+256, 256+256, 256+64)
        self.conv_up5 = _pm_conru(512, 512)
        self.conv_up4 = _pm_conru(512 + c[3], 512)
        self.conv_up3 = _pm_conrut(512 + c[3], 256)
        self.conv_up2 = _pm_conru(256 + c[2], 256)
        self.conv_up1 = _pm_conru(256 + c[2], 256)
        self.conv_up0 = _pm_conru(256 + c[0], 128)
        self.conv_up00 = nn.Sequential(nn.Conv2d(128 + cin, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                                       nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                                       nn.Conv2d(64, out_ch, 3, padding=1))
        self.grad_ckpt = False

    def set_grad_ckpt(self, on=True):
        self.grad_ckpt = on

    def zero_init_modules(self):
        return []

    def forward(self, x, tx_agl):
        B, _, H, W = x.shape
        x = torch.cat([x, (tx_agl.to(x.dtype) - 2.5)[:, None, None, None].expand(B, 1, H, W)], 1)
        ck = (lambda m, t: checkpoint(m, t, use_reentrant=False)) if self.grad_ckpt and self.training \
            else (lambda m, t: m(t))
        x1 = self.layer1(x)                         # 1/4, 64
        x2 = ck(self.layer2, x1)                    # 1/4, 256
        x3 = self.reduce(x2)
        x4 = ck(self.layer3, x3)                    # 1/8, 512
        x5 = ck(self.layer4, x4)                    # 1/8, 512 (dilated)
        x6 = ck(self.layer5, x5)                    # 1/8, 1024 (dilated)
        x8 = self.fc1(self.aspp(x6))
        u = torch.cat([self.conv_up5(x8), x5], 1)
        u = torch.cat([self.conv_up4(u), x4], 1)
        u = self.conv_up3(u)                        # transposed conv: 1/8 -> 1/4 (63 + 1 px, padded below)
        u = F.pad(u, (0, x3.shape[-1] - u.shape[-1], 0, x3.shape[-2] - u.shape[-2]))
        u = torch.cat([u, x3], 1)
        u = torch.cat([self.conv_up2(u), x2], 1)
        u = torch.cat([self.conv_up1(u), x1], 1)
        u = self.conv_up0(u)
        # float32: bilinear backward uses atomic adds, very slow in bfloat16
        u = F.interpolate(u.float(), size=(H, W), mode="bilinear", align_corners=False).to(x.dtype)
        return self.conv_up00(torch.cat([u, x], 1))


# ---------------------------------------------------------------------------
# Residual U-Net with an ASPP bottleneck: a pure CNN for comparison with the transformer.
# The design follows the ICASSP 2025 indoor pathloss challenge's top entries (U-Nets with
# dilated / ASPP context on physics input features) and the residual-encoder U-Net that
# "nnU-Net Revisited" (Isensee et al., 2024) recommends as a baseline. block="naf" swaps the
# residual blocks for NAFNet blocks (Chen et al., 2022).

class LayerNorm2d(nn.Module):
    """LayerNorm over channels at each pixel."""

    def __init__(self, ch, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        mu = x32.mean(1, keepdim=True)
        var = (x32 - mu).pow(2).mean(1, keepdim=True)
        y = ((x32 - mu) / torch.sqrt(var + self.eps)).to(x.dtype)
        return y * self.weight[:, None, None] + self.bias[:, None, None]


class NAFBlock(nn.Module):
    """NAFNet block: LayerNorm, 1x1 expand, 3x3 depthwise, SimpleGate, simplified channel attention,
    1x1 project; then a gated 1x1 feed-forward. Both branches start at zero (beta, gamma), so a new
    block is the identity. FiLM on TX height after each norm."""

    def __init__(self, cin, cout, cond_dim, expand=2):
        super().__init__()
        c = cout
        self.proj_in = nn.Conv2d(cin, c, 1) if cin != c else nn.Identity()
        self.n1 = LayerNorm2d(c)
        self.film1 = FiLM(cond_dim, c)
        self.pw1 = nn.Conv2d(c, c * expand, 1)
        self.dw = nn.Conv2d(c * expand, c * expand, 3, padding=1, groups=c * expand)
        self.sca = nn.Conv2d(c * expand // 2, c * expand // 2, 1)
        self.pw2 = nn.Conv2d(c * expand // 2, c, 1)
        self.n2 = LayerNorm2d(c)
        self.film2 = FiLM(cond_dim, c)
        self.ff1 = nn.Conv2d(c, c * expand, 1)
        self.ff2 = nn.Conv2d(c * expand // 2, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    @staticmethod
    def _gate(x):
        a, b = x.chunk(2, 1)
        return a * b

    def forward(self, x, cond):
        x = self.proj_in(x)
        h = self._gate(self.dw(self.pw1(self.film1(self.n1(x), cond))))
        h = h * self.sca(F.adaptive_avg_pool2d(h, 1))
        x = x + self.pw2(h) * self.beta
        h = self._gate(self.ff1(self.film2(self.n2(x), cond)))
        return x + self.ff2(h) * self.gamma


try:
    # The compiled kernel that the mamba-ssm package installs as a top-level module. Imported on its
    # own: `import mamba_ssm` also loads its language-model code, which needs a matching transformers.
    import selective_scan_cuda as _ssc
except Exception:                        # not installed, or no CUDA build
    _ssc = None


class _SelectiveScanCUDA(torch.autograd.Function):
    """mamba_ssm.ops.selective_scan_interface.SelectiveScanFn (with z, delta_bias and softplus), calling
    the selective_scan_cuda kernel directly."""

    @staticmethod
    def forward(ctx, u, delta, A, B, C, D, z, delta_bias):
        B, C = B.unsqueeze(1).contiguous(), C.unsqueeze(1).contiguous()        # (b, 1, n, l): one group
        out, x, *rest = _ssc.fwd(u, delta, A, B, C, D, z, delta_bias, True)
        ctx.save_for_backward(u, delta, A, B, C, D, z, delta_bias, x, out)
        return rest[0]                                                          # out * silu(z)

    @staticmethod
    def backward(ctx, dout):
        u, delta, A, B, C, D, z, delta_bias, x, out = ctx.saved_tensors
        du, ddelta, dA, dB, dC, dD, ddelta_bias, dz, *_ = _ssc.bwd(
            u, delta, A, B, C, D, z, delta_bias, dout.contiguous(), x, out, None, True, False)
        return du, ddelta, dA, dB.squeeze(1), dC.squeeze(1), dD, dz, ddelta_bias


def _mamba_scan_cuda(u, delta, A, B, C, D, z, delta_bias):
    return _SelectiveScanCUDA.apply(u, delta, A, B, C, D, z, delta_bias)


if _ssc is None:
    _mamba_scan_cuda = None


def selective_scan_ref(u, delta, A, B, C, D, z, delta_bias):
    """Mamba's selective scan, plain PyTorch (one step per sequence position; for tests and CPU).
    u, delta, z (b, d, l); A (d, n); B, C (b, n, l); D, delta_bias (d,). Same maths as
    mamba_ssm.selective_scan_fn(..., delta_softplus=True)."""
    delta = F.softplus(delta + delta_bias[:, None])
    dA = torch.exp(delta[..., None] * A[None, :, None, :])                    # (b, d, l, n)
    dBu = delta[..., None] * B.transpose(1, 2)[:, None] * u[..., None]        # (b, d, l, n)
    h = torch.zeros_like(dA[:, :, 0])
    ys = []
    for i in range(u.shape[-1]):
        h = dA[:, :, i] * h + dBu[:, :, i]
        ys.append((h * C[:, None, :, i]).sum(-1))
    y = torch.stack(ys, -1) + u * D[:, None]
    return y * F.silu(z)


class Mamba1D(nn.Module):
    """Mamba (S6) layer, Gu & Dao 2023, on (B, C, L) sequences: input projection to x and gate z,
    causal depthwise conv, input-dependent (delta, B, C), selective scan, output projection.
    Sizes and initialisation follow mamba_ssm.Mamba's defaults (d_state 16, expand 2, d_conv 4)."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        d = expand * d_model
        self.dt_rank = math.ceil(d_model / 16)
        self.d_state = d_state
        self.in_proj = nn.Conv1d(d_model, 2 * d, 1, bias=False)
        self.conv = nn.Conv1d(d, d, d_conv, groups=d, padding=d_conv - 1)
        self.x_proj = nn.Conv1d(d, self.dt_rank + 2 * d_state, 1, bias=False)
        self.dt_proj = nn.Conv1d(self.dt_rank, d, 1)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(d) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))          # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d, 1))
        self.D = nn.Parameter(torch.ones(d))
        self.out_proj = nn.Conv1d(d, d_model, 1, bias=False)

    def forward(self, u):
        L = u.shape[-1]
        x, z = self.in_proj(u).chunk(2, 1)
        x = F.silu(self.conv(x)[..., :L])
        dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], 1)
        delta = F.conv1d(dt, self.dt_proj.weight)                               # bias goes in as delta_bias
        A = -torch.exp(self.A_log.float())
        args = [t.float().contiguous() for t in (x, delta)] + [A] + \
               [t.float().contiguous() for t in (Bm, Cm)] + [self.D.float()] + [z.float().contiguous()]
        if u.is_cuda and _mamba_scan_cuda is not None:
            y = _mamba_scan_cuda(*args, self.dt_proj.bias.float().contiguous())
        elif u.is_cuda:
            raise RuntimeError("Mamba blocks on CUDA need the selective_scan_cuda kernel from the mamba-ssm "
                               "package (pip install mamba-ssm --no-build-isolation --no-deps); the plain "
                               "PyTorch scan is far too slow to train with")
        else:
            y = selective_scan_ref(*args, delta_bias=self.dt_proj.bias.float())
        return self.out_proj(y.to(u.dtype))


class MambaConvBlock(nn.Module):
    """RadioMamba block (Jia, Cheng, Wang et al. 2025, arXiv 2508.09140, Eqs. 21-25): a local branch
    X + PW(GELU(DW3x3(X))) plus a global branch that scans the LayerNorm'd map as one raster-order
    sequence forwards and backwards with the same Mamba layer; the two are added. FiLM on TX height
    after the norm, as in the other blocks."""

    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        c = cout
        self.proj_in = nn.Conv2d(cin, c, 1) if cin != c else nn.Identity()
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.pw = nn.Conv2d(c, c, 1)
        self.norm = LayerNorm2d(c)
        self.film = FiLM(cond_dim, c)
        self.mamba = Mamba1D(c)

    def forward(self, x, cond):
        x = self.proj_in(x)
        B, C, H, W = x.shape
        local = x + self.pw(F.gelu(self.dw(x)))
        s = self.film(self.norm(x), cond).flatten(2)                            # (B, C, H*W), row-major
        fwd, bwd = self.mamba(torch.cat([s, s.flip(-1)], 0)).chunk(2, 0)
        return local + (fwd + bwd.flip(-1)).view(B, C, H, W)


class FFTFilter(nn.Module):
    """RadioDiff's adaptive FFT filter (Wang et al. 2024, arXiv 2408.08593; BlockFFT in their code):
    GroupNorm, 3x3 conv, then a learnable complex weight per channel and frequency on the map's 2D
    spectrum, so every output pixel depends on the whole map. Added to the input through a per-channel
    scale that starts at zero, so a new filter leaves a trained network's output unchanged."""

    def __init__(self, ch, size):
        super().__init__()
        self.norm = nn.GroupNorm(min(32, ch // 4), ch)
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)
        self.weight = nn.Parameter(torch.randn(ch, size, size // 2 + 1, 2) * 0.02)
        self.gamma = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, x):
        H, W = x.shape[-2:]
        h = self.conv(self.norm(x)).float()
        f = torch.fft.rfft2(h, norm="ortho") * torch.view_as_complex(self.weight.float())
        h = torch.fft.irfft2(f, s=(H, W), norm="ortho")
        return x + self.gamma * h.to(x.dtype)


class _UStage(nn.Module):
    def __init__(self, cin, cout, n, cond_dim, block):
        super().__init__()
        B = {"res": ResBlock, "naf": NAFBlock, "mamba": MambaConvBlock}[block]
        self.blocks = nn.ModuleList([B(cin if i == 0 else cout, cout, cond_dim) for i in range(n)])
        self.grad_ckpt = False

    def forward(self, x, cond):
        for b in self.blocks:
            x = checkpoint(b, x, cond, use_reentrant=False) if self.grad_ckpt and self.training else b(x, cond)
        return x


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling, residual: 1x1, three dilated 3x3 and a whole-map average,
    concatenated, projected back and added to the input."""

    def __init__(self, ch, rates, branch_ch=None):
        super().__init__()
        bc = branch_ch or ch // 2
        self.norm = nn.GroupNorm(min(32, ch // 4), ch)
        self.branches = nn.ModuleList([nn.Conv2d(ch, bc, 1)] +
                                      [nn.Conv2d(ch, bc, 3, padding=r, dilation=r) for r in rates])
        self.pool = nn.Conv2d(ch, bc, 1)
        self.proj = nn.Conv2d(bc * (len(rates) + 2), ch, 1)

    def forward(self, x):
        h = F.gelu(self.norm(x))
        outs = [F.gelu(b(h)) for b in self.branches]
        outs.append(F.gelu(self.pool(F.adaptive_avg_pool2d(h, 1))).expand(-1, -1, *h.shape[-2:]))
        return x + self.proj(torch.cat(outs, 1))


class ResUNet(nn.Module):
    """U-Net of residual (or NAFNet) blocks with an ASPP bottleneck.

        level   size      channels   (defaults)
        0       256x256   ch[0]      enc[0] blocks            -> skip   ... dec[0] blocks -> head
        1       128x128   ch[1]      enc[1]                   -> skip   ... dec[1]
        ...
        L-1     256/2^(L-1)          enc[L-1] blocks, then ASPP (rates at that size)

    Down: 2x2 stride-2 conv. Up: 2x2 transposed conv, concatenated with the skip, 1x1 merge, then
    the level's decoder blocks. TX height conditions every block (FiLM), as in the transformer.
    Output (2, H, W), scaled like the other models (lunar.model.output_to_db).

    Options (all off by default, so older checkpoints rebuild unchanged):
        mamba_levels  levels whose encoder and decoder blocks are RadioMamba blocks (MambaConvBlock)
        fft           RadioDiff's FFT filter after the ASPP bottleneck (FFTFilter)
        aux_ch        an extra head with this many channels, returned by forward(..., aux=True)
                      (used for the Helmholtz outline target, lunar.helmholtz)
        time_cond     forward takes a diffusion time t in [0, 1] as extra conditioning"""

    def __init__(self, in_ch, ch=(64, 128, 192, 320, 448), enc=(2, 2, 3, 3, 3), dec=(2, 2, 2, 2),
                 block="res", aspp_rates=(2, 4, 6), cond_dim=128, out_ch=2, grid=256,
                 mamba_levels=(), fft=False, aux_ch=0, time_cond=False):
        super().__init__()
        assert len(enc) == len(ch) and len(dec) == len(ch) - 1 and block in ("res", "naf")
        self.config = dict(in_ch=in_ch, ch=tuple(ch), enc=tuple(enc), dec=tuple(dec), block=block,
                           aspp_rates=tuple(aspp_rates), cond_dim=cond_dim, out_ch=out_ch, grid=grid)
        # recorded only when used, so existing checkpoints' configs stay as they were
        for k, v, off in (("mamba_levels", tuple(mamba_levels), ()), ("fft", fft, False),
                          ("aux_ch", aux_ch, 0), ("time_cond", time_cond, False)):
            if v != off:
                self.config[k] = v
        self.time_cond = time_cond
        blk = lambda i: "mamba" if i in mamba_levels else block
        self.cond = nn.Sequential(nn.Linear(32 if time_cond else 16, cond_dim), nn.GELU(),
                                  nn.Linear(cond_dim, cond_dim))
        self.stem = nn.Conv2d(in_ch, ch[0], 3, padding=1, padding_mode="replicate")
        self.enc = nn.ModuleList([_UStage(ch[i], ch[i], enc[i], cond_dim, blk(i)) for i in range(len(ch))])
        self.down = nn.ModuleList([nn.Conv2d(ch[i], ch[i + 1], 2, stride=2) for i in range(len(ch) - 1)])
        self.aspp = ASPP(ch[-1], aspp_rates)
        self.fft = FFTFilter(ch[-1], grid // 2 ** (len(ch) - 1)) if fft else None
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(len(ch) - 1)])
        self.merge = nn.ModuleList([nn.Conv2d(2 * ch[i], ch[i], 1) for i in range(len(ch) - 1)])
        self.dec = nn.ModuleList([_UStage(ch[i], ch[i], dec[i], cond_dim, blk(i)) for i in range(len(ch) - 1)])
        c0 = ch[0]
        self.head = nn.Sequential(nn.GroupNorm(min(32, c0 // 4), c0), nn.GELU(), nn.Conv2d(c0, out_ch, 1))
        self.direct = nn.Conv2d(c0, out_ch, 1)
        self.aux = nn.Sequential(nn.GroupNorm(min(32, c0 // 4), c0), nn.GELU(), nn.Conv2d(c0, aux_ch, 1)) \
            if aux_ch else None

    def set_grad_ckpt(self, on=True):
        for m in self.modules():
            if isinstance(m, _UStage):
                m.grad_ckpt = on

    def zero_init_modules(self):
        return []

    def _embed_cond(self, tx_agl, t=None):
        freqs = 2 ** torch.arange(8, device=tx_agl.device, dtype=torch.float32) * math.pi / 8
        a = (tx_agl.float()[:, None] - 2.5) * freqs
        feats = [a.sin(), a.cos()]
        if self.time_cond:
            b = t.float()[:, None] * (2 ** torch.arange(8, device=t.device, dtype=torch.float32) * math.pi)
            feats += [b.sin(), b.cos()]
        return self.cond(torch.cat(feats, 1))

    def forward(self, x, tx_agl, t=None, aux=False):
        cond = self._embed_cond(tx_agl, t)
        h = self.stem(x)
        skips = []
        for i, stage in enumerate(self.enc):
            h = stage(h, cond)
            if i < len(self.down):
                skips.append(h)
                h = self.down[i](h)
        h = self.aspp(h)
        if self.fft is not None:
            h = self.fft(h)
        for i in reversed(range(len(self.up))):
            h = self.merge[i](torch.cat([self.up[i](h), skips[i]], 1))
            h = self.dec[i](h, cond)
        out = self.head(h) + self.direct(h)
        return (out, self.aux(h)) if aux else out


ARCHS = {
    "tfm_unet": PathlossTransformerUNet,
    "tfm_unet_polar": PolarBranchTransformerUNet,
    "tfm_unet_mlphead": MLPHeadTransformerUNet,
    "transunet": TransUNet,
    "pmnet": PMNet,
    "resunet": ResUNet,
}


def output_to_db(out, formula_db, pl_range, residual):
    """Network output -> pathloss in dB. Full-map mode scales [0, 1] to the
    dataset range; residual mode adds a correction (in units of 10 dB) to the
    formula prediction."""
    if residual:
        return formula_db + out * 10.0
    lo, hi = pl_range
    return lo + (hi - lo) * out


@torch.no_grad()
def program_formula_init(model, feature_names, pl_range, residual,
                         formula_center=100.0, formula_scale=30.0, blur=True):
    """Hand-set weights so the untrained network outputs the formula map, lightly smoothed.

    Full-map mode: channels 0 and 1 of the full-resolution path become copies of
    the formula_415 / formula_58 input channels. They run stem -> enc0 -> skip
    -> dec0 -> direct read-out with no nonlinearity in between: the residual
    branches are zeroed on those two channels only, the dec0 skip projection
    routes them through, and the direct read-out undoes the input scaling and
    the [0, 1] output scaling. The normalized head starts at zero.

    Every other weight keeps its random init, so the rest of the network (the
    transformer included) computes features from the first step but adds
    nothing to the output until training gives the read-outs non-zero weight.

    blur: the stem copies the formula through a 3x3 binomial kernel instead of
    the centre tap. The formula switches abruptly between lit and blocked, so a
    shadow boundary misplaced by a pixel relative to the ray tracer costs the
    full step; a mild blur halves that cost at the edge. Away from edges the
    formula map is smooth and the blur changes it by hundredths of a dB (more
    within a few metres of the TX, where FSPL curves sharply).

    Residual mode needs only a zero output, which already means "the formula".
    """
    head = model.head[-1]
    head.weight.zero_(); head.bias.zero_()
    model.direct.weight.zero_(); model.direct.bias.zero_()
    for m in model.zero_init_modules():
        m.weight.zero_(); m.bias.zero_()
    if residual:
        return
    c0 = model.config["ch"][0]
    lo, hi = pl_range
    for k, band in enumerate(("415", "58")):
        src = feature_names.index(f"formula_{band}")
        model.stem.weight[k].zero_(); model.stem.bias[k] = 0
        if blur:
            b = torch.tensor([1.0, 2.0, 1.0])
            model.stem.weight[k, src] = torch.outer(b, b) / 16
        else:
            model.stem.weight[k, src, 1, 1] = 1.0
        for blk in list(model.enc0.blocks) + list(model.dec0.blocks):
            blk.c2.weight[k].zero_(); blk.c2.bias[k] = 0
        skip = model.dec0.blocks[0].skip                    # 1x1 conv over cat([up1(d1), s0])
        skip.weight[k].zero_(); skip.bias[k] = 0
        skip.weight[k, c0 + k, 0, 0] = 1.0
        # out = (dB - lo) / (hi - lo) with dB = center + scale * copy
        model.direct.weight[k, k, 0, 0] = formula_scale / (hi - lo)
        model.direct.bias[k] = (formula_center - lo) / (hi - lo)


@torch.no_grad()
def warm_start(model, state):
    """Load a trained PathlossTransformerUNet state dict into `model` (any arch).

    Matching tensors are copied. A stem with extra input channels (polar
    variant) gets the trained weights on the original channels and zeros on the
    new ones. Modules from zero_init_modules() are zeroed, so the model's output
    equals the trained model's until training moves the new parts. Connections that the
    checkpoint already has (e.g. a polar branch trained with freeze_base) are kept.
    Returns the names of parameters that were left at their fresh init.
    """
    own = model.state_dict()
    fresh = []
    for k, v in own.items():
        if k in state and state[k].shape == v.shape:
            v.copy_(state[k])
        elif k == "stem.weight" and k in state and state[k].shape[1] < v.shape[1] \
                and state[k].shape[0] == v.shape[0] and state[k].shape[2:] == v.shape[2:]:
            v.zero_()
            v[:, :state[k].shape[1]] = state[k]
        else:
            fresh.append(k)
    fresh_set = set(fresh)
    for name, m in model.named_modules():
        if any(m is z for z in model.zero_init_modules()) and f"{name}.weight" in fresh_set:
            m.weight.zero_(); m.bias.zero_()          # only new connections; trained ones are kept
    return fresh
