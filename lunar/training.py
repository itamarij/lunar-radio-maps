"""Inputs, cached physics, augmentation, and loss for training a network.

The physics is computed once by scripts/precompute_physics.py and stored in a cache folder,
data/physics/<split>/ for the LOS formula (CHANNELS) or data/physics_rt/<split>/ for the
ray-tracing physics (RT_CHANNELS):

  feat.npy   float16 (N, C, H, W)  input channels (not yet standardized)
  formula.npy float32 (N, 2, H, W) the physics' prediction per band, in dB (the residual base)
  pl.npy     float32 (N, 2, H, W)  ground-truth pathloss per band, in dB
  mask.npy   bool    (N, 2, H, W)  True = scored pixel
  tx.npy     int16   (N, 2)        TX row, col
  index.npy  int64   (N,)          row of each map in the original split
  info.json                        which physics and weights made the cache
  stats.json (train only)          channel names, means / stds, per-band mean pathloss and
                                   the residual base's RMSE per band
"""

import json
from pathlib import Path

import numpy as np
import torch

from .data import BANDS, DATA_DIR
from .physics import RX_HEIGHT_M, distance_3d, los_features

CACHE_DIR = DATA_DIR / "physics"
RT_CACHE_DIR = DATA_DIR / "physics_rt"

CHANNELS = (
    "height_rel_tx",      # terrain height minus antenna height (m); carries the TX height
    "log10_dist",         # log10 of 3D distance to the TX
    "formula_415",        # the formula's map (dB)
    "formula_58",
    "log1p_blocked_m",    # LOS features, compressed so long tails don't dominate
    "log1p_n_bumps",
    "asinh_max_depth",    # signed: negative = clearance on a clear path
    "log1p_d_tx_first",
    "log1p_d_last_rx",
)


RT_CHANNELS = (
    "height_rel_tx",      # terrain height minus antenna height (m)
    "log10_dist",         # log10 of 3D distance to the TX
    "phys_415",           # the fitted ray-tracing physics (dB), also the residual base
    "phys_58",
    *[f"pl_{k}_{b}" for b in BANDS for k in ("dir", "scat", "scat2", "thru", "spec")],
                          # each mechanism alone, as a pathloss in dB (capped at RT_CAP_DB when absent)
    "lit_frac",           # share of the pixel's 2x2 receivers that see the TX
    "asinh_max_depth",    # signed clearance of the line to the pixel center: negative = clear
    "log1p_blocked_m",
    "log1p_n_bumps",
    "log1p_d_tx_first",
    "log1p_d_last_rx",
    "slope",              # terrain gradient magnitude (m per m)
    "curvature",          # terrain Laplacian (m per m^2): ridges negative, hollows positive
    "tx_agl",             # TX height above its ground (m), the same everywhere
    "cos_inc",            # cos of the angle between the ground normal and the line to the TX:
                          # 0 = grazing, < 0 = ground facing away. Sionna weighs each ray by 1/|cos|,
                          # so the truth is noisy and biased where this is small (Dec 11 study)
    "sin_elev",           # sine of the TX's elevation angle seen from the receiver
    "radial_slope",       # terrain slope along the direction to the TX (m per m, > 0 = rising toward it)
    "lit_q0", "lit_q1", "lit_q2", "lit_q3",
                          # whether each quarter of the pixel sees the TX (row-major 2x2: top-left,
                          # top-right, bottom-left, bottom-right). Not rotation invariant: augment()
                          # transforms them as a half-pixel image (see QUAD)
    "log1p_edge_dist",    # distance (px) to the nearest tile edge: the truth's edge row is interpolated
)
QUAD = ("lit_q0", "lit_q1", "lit_q2", "lit_q3")
RT_CAP_DB = 250.0


def rt_channels(s, fit, tables, device="cpu", **physics):
    """Ray-tracing input channels (len(RT_CHANNELS), H, W) and the physics' maps (2, H, W).

    fit: a lunar.physics_formula.PhysicsFormula with LOS terms (its predict is the base).
    physics: options for raytrace.mechanisms; the defaults are the best config found
    (scale256 TX frame, 2x2 receivers, blur 0.5 / 0.4, ground lit through hills)."""
    from . import raytrace as rt                     # local import: raytrace imports torch.compile machinery
    opts = dict(tx_frame="scale256", subpixel=2, tx_thru=True, blur={"415": 0.5, "58": 0.4})
    opts.update(physics)
    hm = np.asarray(s["hm"], np.float32)
    mech = rt.mechanisms(hm, s["tx"], s["tx_z"], s["tx_agl"], device=device, tables=tables, **opts)
    txp = rt.tx_position(s["tx"], hm.shape, opts["tx_frame"])
    f = los_features(hm, txp, s["tx_z"], device=device)
    base = np.stack([fit.predict(mech, f, b) for b in BANDS]).astype(np.float32)
    mech_db = [np.minimum(rt.pl_offset_db(b) - 10 * np.log10(np.maximum(mech[b][f"p_{k}"], 1e-30)), RT_CAP_DB)
               for b in BANDS for k in ("dir", "scat", "scat2", "thru", "spec")]
    gr, gc = np.gradient(hm)
    lap = np.gradient(gr, axis=0) + np.gradient(gc, axis=1)
    rr, cc = np.meshgrid(np.arange(hm.shape[0], dtype=np.float32), np.arange(hm.shape[1], dtype=np.float32),
                         indexing="ij")
    dr, dc, dz = txp[0] - rr, txp[1] - cc, s["tx_z"] - (hm + RX_HEIGHT_M)
    d3 = np.sqrt(dr ** 2 + dc ** 2 + dz ** 2).clip(1e-3)
    dh = np.sqrt(dr ** 2 + dc ** 2).clip(1e-3)
    cos_inc = (-gr * dr - gc * dc + dz) / (np.sqrt(gr ** 2 + gc ** 2 + 1) * d3)
    if mech["lit_sub"].shape[0] != 4:
        raise ValueError("the quarter-pixel lit channels need subpixel=2")
    edge = np.minimum(np.minimum(rr, hm.shape[0] - 1 - rr), np.minimum(cc, hm.shape[1] - 1 - cc))
    feat = np.stack([
        hm - s["tx_z"],
        np.log10(np.maximum(mech["d3"], 1.0)),
        base[0], base[1],
        *mech_db,
        mech["lit_frac"],
        np.arcsinh(f["max_depth"]),
        np.log1p(f["blocked_m"]),
        np.log1p(f["n_bumps"]),
        np.log1p(f["d_tx_first"]),
        np.log1p(f["d_last_rx"]),
        np.hypot(gr, gc),
        lap,
        np.full_like(hm, float(s["tx_agl"])),
        cos_inc,
        dz / d3,
        (gr * dr + gc * dc) / dh,
        *mech["lit_sub"],
        np.log1p(edge),
    ]).astype(np.float32)
    return feat, base


def physics_channels(s, formula, device="cpu"):
    """Input channels (9, H, W) and the formula's maps (2, H, W) for one sample."""
    f = los_features(s["hm"], s["tx"], s["tx_z"], device=device)
    pred = formula.predict(s["hm"], s["tx"], s["tx_z"], feat=f)
    d3 = distance_3d(s["hm"], s["tx"], s["tx_z"])
    feat = np.stack([
        s["hm"] - s["tx_z"],
        np.log10(np.maximum(d3, 1.0)),
        pred["415"], pred["58"],
        np.log1p(f["blocked_m"]),
        np.log1p(f["n_bumps"]),
        np.arcsinh(f["max_depth"]),
        np.log1p(f["d_tx_first"]),
        np.log1p(f["d_last_rx"]),
    ]).astype(np.float32)
    return feat, np.stack([pred[b] for b in BANDS]).astype(np.float32)


def augment(tensors, k, flip, quad=None):
    """Rotate by k * 90 degrees and optionally mirror. Same transform for every tensor.

    quad: (start, stop) channel range of the first tensor holding 2x2 quarter-pixel maps (row-major).
    Those are moved as one half-pixel image (pixel_shuffle, transform, pixel_unshuffle), so that each
    channel still means the same quarter of its pixel afterwards."""
    out = []
    for i, t in enumerate(tensors):
        if i == 0 and quad is not None:
            a, b = quad
            fine = torch.nn.functional.pixel_shuffle(t[..., a:b, :, :], 2)
            fine = torch.rot90(fine, k, dims=(-2, -1))
            fine = torch.flip(fine, dims=(-1,)) if flip else fine
            q = torch.nn.functional.pixel_unshuffle(fine, 2)
        t = torch.rot90(t, k, dims=(-2, -1))
        t = torch.flip(t, dims=(-1,)) if flip else t
        if i == 0 and quad is not None:
            t = torch.cat([t[..., :a, :, :], q, t[..., b:, :, :]], dim=-3)
        out.append(t)
    return out


def quad_range(channels):
    """(start, stop) of the quarter-pixel channels within a channel list, or None."""
    channels = list(channels)
    if not all(c in channels for c in QUAD):
        return None
    a = channels.index(QUAD[0])
    if tuple(channels[a:a + 4]) != QUAD:
        raise ValueError("the quarter-pixel channels must be kept together and in order")
    return a, a + 4


def unaugment(t, k, flip):
    """Undo augment(t, k, flip)."""
    t = torch.flip(t, dims=(-1,)) if flip else t
    return torch.rot90(t, -k, dims=(-2, -1))


DIHEDRAL = [(k, flip) for k in range(4) for flip in (False, True)]   # the 8 rotations and mirrors


# Truth noise variance (dB^2) per pixel group, 415 / 5.8 GHz: the pixel-to-pixel part of the
# rt_w32 network's residual on 150 val maps (Dec 11 study, an upper bound on the noise).
NOISE_VAR_DB2 = {"lit_face": (0.12, 0.15), "lit_graze": (4.67, 4.97), "lit_back": (2.16, 2.34),
                 "shadow_face": (2.10, 6.86), "shadow_away": (5.43, 8.76)}


def noise_weights(lit_frac, cos_inc, eps):
    """Per-pixel loss weights 1 / (noise variance + eps), (B, 2, H, W), from lit_frac and cos_inc (B, H, W).
    eps (dB^2) caps how much clean pixels can dominate."""
    lit = lit_frac > 0.99
    groups = [("lit_face", lit & (cos_inc >= 0.02)), ("lit_graze", lit & (cos_inc >= 0) & (cos_inc < 0.02)),
              ("lit_back", lit & (cos_inc < 0)), ("shadow_face", ~lit & (cos_inc >= 0.02)),
              ("shadow_away", ~lit & (cos_inc < 0.02))]
    var = torch.zeros(lit.shape[0], 2, *lit.shape[1:], device=lit_frac.device)
    for name, sel in groups:
        for k in (0, 1):
            var[:, k][sel] = NOISE_VAR_DB2[name][k]
    return 1.0 / (var + eps)


def masked_loss(pred, truth, mask, band_weights=None, pixel_weights=None):
    """Mean squared error over scored pixels, per band, in units of (10 dB)^2.

    pred, truth: (B, 2, H, W) in dB; mask: (B, 2, H, W) bool.
    Pixels are pooled across the batch within each band (like the metric). The bands are then
    averaged with band_weights (default 50/50).
    """
    m = mask.float() if pixel_weights is None else mask.float() * pixel_weights
    per_band = (((pred - truth) / 10.0) ** 2 * m).sum(dim=(0, 2, 3)) / m.sum(dim=(0, 2, 3)).clamp(min=1e-6)
    if band_weights is None:
        return per_band.mean(), per_band
    w = torch.as_tensor(band_weights, dtype=per_band.dtype, device=per_band.device)
    return (w * per_band).sum() / w.sum(), per_band


def grad_loss(pred, truth, mask, band_weights=None):
    """Squared error of the 1 px finite differences (horizontal and vertical), per band, in (10 dB)^2.

    It is the MSE of the error map's gradient, so it weights edge structure (shadow boundaries)
    more than masked_loss does; a pair of pixels counts only when both are scored. Like MSE it is
    lowest at the conditional mean, so pixel noise in the labels does not bias it."""
    e, m = (pred - truth) / 10.0, mask.float()
    dx, mx = e[..., :, 1:] - e[..., :, :-1], m[..., :, 1:] * m[..., :, :-1]
    dy, my = e[..., 1:, :] - e[..., :-1, :], m[..., 1:, :] * m[..., :-1, :]
    num = (dx ** 2 * mx).sum(dim=(0, 2, 3)) + (dy ** 2 * my).sum(dim=(0, 2, 3))
    per_band = num / (mx.sum(dim=(0, 2, 3)) + my.sum(dim=(0, 2, 3))).clamp(min=1e-6)
    if band_weights is None:
        return per_band.mean()
    w = torch.as_tensor(band_weights, dtype=per_band.dtype, device=per_band.device)
    return (w * per_band).sum() / w.sum()


def score_band_weights(base_rmse):
    """Band weights for masked_loss that match the official score.

    The score is sum_b RMSE_b / best_b. Its slope in band b's MSE is 1 / (2 RMSE_b best_b); with
    RMSE_b and best_b both near the base model's RMSE, that is proportional to 1 / base_rmse_b^2.
    base_rmse: per-band RMSE (dB) in BANDS order."""
    w = 1.0 / np.asarray(base_rmse, np.float64) ** 2
    return (w / w.mean()).tolist()


class CachedMaps(torch.utils.data.Dataset):
    """Maps from a physics cache, ready for the network.

    inputs  "physics": all 9 channels, standardized with the train stats
            "plain":   terrain height relative to the TX + a one-hot TX marker
    Arrays are opened lazily so DataLoader workers each get their own handle.
    """

    def __init__(self, root, stats, inputs="physics", augment=False, rows=None, channels=None, zero=(), extra=()):
        """channels: names of the cached channels to use, in cache order (default all).
        zero: names among them to set to 0 (their train mean) after standardizing. Unlike leaving them
        out, the network keeps its shape, so a run with the same seed starts from the same weights."""
        self.root = Path(root)
        names = list(stats["channels"])
        self.keep = list(range(len(names))) if channels is None else [names.index(c) for c in channels]
        if channels is not None and self.keep != sorted(self.keep):
            raise ValueError("channels must be in cache order")
        kept = [names[i] for i in self.keep]
        self.quad = quad_range(kept)
        self.zero = [kept.index(c) for c in zero]
        self.mean = torch.tensor(stats["channel_mean"], dtype=torch.float32)[self.keep, None, None]
        self.std = torch.tensor(stats["channel_std"], dtype=torch.float32)[self.keep, None, None]
        self.inputs = inputs
        self.augment = augment
        n = len(np.load(self.root / "index.npy"))
        self.rows = np.arange(n) if rows is None else np.asarray(rows)
        self._arr = None
        self.extra = tuple(extra)
        self.names = names

    def __len__(self):
        return len(self.rows)

    def _arrays(self):
        if self._arr is None:
            self._arr = {k: np.load(self.root / f"{k}.npy", mmap_mode="r")
                         for k in ("feat", "formula", "pl", "mask", "tx")}
        return self._arr

    def __getitem__(self, k):
        a, r = self._arrays(), self.rows[k]
        x = (torch.from_numpy(np.asarray(a["feat"][r][self.keep], np.float32)) - self.mean) / self.std
        x[self.zero] = 0.0
        if self.inputs == "plain":
            marker = torch.zeros_like(x[:1])
            marker[0, int(a["tx"][r][0]), int(a["tx"][r][1])] = 1.0
            x = torch.cat([x[:1], marker])
        elif self.inputs != "physics":
            raise ValueError(f"unknown inputs {self.inputs!r}")
        if self.extra:
            x = torch.cat([x, derived_channels(np.asarray(a["feat"][r], np.float32), self.names, self.extra)])
        formula = torch.from_numpy(np.array(a["formula"][r]))
        pl = torch.from_numpy(np.array(a["pl"][r]))
        mask = torch.from_numpy(np.array(a["mask"][r]))
        if self.augment:
            k90 = int(torch.randint(4, ()))
            flip = bool(torch.randint(2, ()))
            x, formula, pl, mask = augment([x, formula, pl, mask], k90, flip, self.quad)
        return {"x": x.contiguous(), "formula": formula.contiguous(), "pl": pl.contiguous(),
                "mask": mask.contiguous(), "row": int(r)}


def n_inputs(inputs, stats=None):
    """Input channel count: every cached channel for "physics" (from stats when given), 2 for "plain"."""
    if inputs == "plain":
        return 2
    return len(stats["channels"]) if stats else len(CHANNELS)


def load_stats(cache_dir=CACHE_DIR):
    return json.loads((Path(cache_dir) / "train" / "stats.json").read_text())


MECHANISMS = ("pl_dir", "pl_scat", "pl_scat2", "pl_thru", "pl_spec")


def n_derived(extra):
    return sum({"best_mech": 14, "lit_edge": 1}[e] for e in extra)


def derived_channels(feat, names, extra):
    """Extra input channels computed from one map's raw cached channels (C, H, W), already scaled.
    best_mech: per band, the strongest mechanism's pathloss, its margin over the second strongest, and
        which mechanism it is (one-hot over direct, scatter, 2nd scatter, through-terrain, specular).
    lit_edge: Sobel magnitude of the lit fraction (the line-of-sight / shadow border)."""
    out = []
    t = torch.from_numpy(feat)
    for e in extra:
        if e == "best_mech":
            for band in ("415", "58"):
                pl = torch.stack([t[names.index(f"{m}_{band}")] for m in MECHANISMS])
                two = torch.topk(pl, 2, dim=0, largest=False)
                out += [(two.values[0] - 100.0) / 30.0, ((two.values[1] - two.values[0]) / 10.0).clamp(0, 5)]
                out += list(torch.nn.functional.one_hot(two.indices[0], len(MECHANISMS)).permute(2, 0, 1).float())
        elif e == "lit_edge":
            lit = t[names.index("lit_frac")][None, None]
            kx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None] / 4
            pad = torch.nn.functional.pad(lit, (1, 1, 1, 1), mode="replicate")
            gx = torch.nn.functional.conv2d(pad, kx)
            gy = torch.nn.functional.conv2d(pad, kx.transpose(2, 3))
            out.append(torch.sqrt(gx ** 2 + gy ** 2)[0, 0] * 2)
        else:
            raise ValueError(f"unknown derived channel set {e!r}")
    return torch.stack(out)


def pool_masked(pred, truth, mask, s):
    """Average-pool prediction and truth over s x s blocks of scored pixels; a block counts only when
    all its pixels are scored."""
    m = mask.float()
    den = torch.nn.functional.avg_pool2d(m, s)
    pp = torch.nn.functional.avg_pool2d(pred * m, s) / den.clamp(min=1e-6)
    tt = torch.nn.functional.avg_pool2d(truth * m, s) / den.clamp(min=1e-6)
    return pp, tt, den > 0.999


def masked_huber(pred, truth, mask, delta_db):
    """Huber loss per band over scored pixels, in (10 dB)^2 units like masked_loss."""
    m = mask.float()
    h = torch.nn.functional.huber_loss(pred / 10.0, truth / 10.0, reduction="none", delta=delta_db / 10.0)
    per_band = (h * m).sum(dim=(0, 2, 3)) / m.sum(dim=(0, 2, 3)).clamp(min=1e-6)
    return per_band.mean(), per_band
