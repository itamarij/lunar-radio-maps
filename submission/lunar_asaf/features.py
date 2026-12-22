"""Batched, GPU-side input features for the neural models.

Everything here is pure torch on (B, H, W) tensors, so the same code builds
the inputs during training (on augmented batches) and inside the submission
predictor (one sample, timed). Each function is a batched port of the
per-sample numpy/torch code in lunar.physics and lunar.formula; tests check
they agree.
"""

import math

import torch
import torch.nn.functional as F

from .bounce import BOUNCE_KEYS, bounce_features
from .formula import TERMS
from .physics import FREQ_HZ, RX_HEIGHT_M
from .rtfeat import RT_KEYS, default_rt_cfg, raytrace_features

BANDS = ("415", "58")
LOS_KEYS = ("blocked_m", "n_bumps", "max_depth", "d_tx_first", "d_last_rx")
# formula channels are fed as (dB - FORMULA_CENTER) / FORMULA_SCALE
FORMULA_CENTER, FORMULA_SCALE = 100.0, 30.0
FEATURE_CENTER_SCALE = (FORMULA_CENTER, FORMULA_SCALE)

# Channels produced by input_features(), in order.
FEATURE_NAMES = (
    "hm_norm",            # heightmap scaled by the dataset range
    "hm_rel_tx",          # terrain height relative to the antenna, /10 m
    "tx_onehot",
    "tx_blob",            # Gaussian bump at the TX (sigma 3 px), easier to see than one pixel
    "log_d3",             # log10 of 3D TX->RX distance, centred
    "elev",               # elevation angle of the RX seen from the TX (rad)
    "lit",                # 1 = straight line is clear
    "log_blocked_m",
    "n_bumps",
    "depth",              # signed log of max_depth (>0 terrain above line, <0 clearance)
    "log_d_tx_first",
    "log_d_last_rx",
    "slope_to_tx",        # terrain slope along the direction towards the TX
    "slope_mag",
    "facing",             # cosine between surface normal and direction to the TX
    "formula_415",        # FSPL + LOS formula prediction, (dB - 100) / 30
    "formula_58",
)

# Optional one-bounce scattering channels (lunar.bounce), appended after FEATURE_NAMES
# when requested. dB channels are fed like the formula map, (dB - 100) / 30.
BOUNCE_NAMES = tuple(f"bounce_{k}" for k in BOUNCE_KEYS)
# Optional ray-tracing mechanism channels (lunar.rtfeat): per band the pathloss of each mechanism
# and the slab loss of the direct line, the number of terrain crossings, and the fitted physics map.
RT_NAMES = tuple(f"rt_{k}" for k in RT_KEYS)
ALL_FEATURE_NAMES = FEATURE_NAMES + BOUNCE_NAMES + RT_NAMES
FEATURE_SETS = {"base": FEATURE_NAMES, "bounce": FEATURE_NAMES + BOUNCE_NAMES,
                "raytrace": FEATURE_NAMES + RT_NAMES, "all": ALL_FEATURE_NAMES}
TX_FRAMES = ("pixel", "scale256")


def tx_in_frame(tx_rc, H, W, frame):
    """Where the TX really is, in pixel coordinates, from its (row, col) index (B, 2).

    "pixel": at the index. "scale256": the simulator's grid spans 256/255 m per pixel while the TX
    was placed at its index in metres from the bottom-left corner, so it sits 255/256 of the index
    from that corner (lunar.raytrace.tx_position, batched)."""
    if frame == "pixel":
        return tx_rc
    if frame == "scale256":
        r, c = tx_rc[:, 0], tx_rc[:, 1]
        return torch.stack([r + (H - 1 - r) / H, c - c / W], 1)
    raise ValueError(f"unknown tx frame {frame!r}")


def feature_settings(ck):
    """The input_features keyword arguments a checkpoint was trained with."""
    return dict(names=ck["feature_names"], bounce_cfg=ck.get("feature_cfg"),
                tx_frame=ck.get("tx_frame", "pixel"), rt_cfg=ck.get("raytrace_cfg"))


def resolve_feature_names(spec):
    """'base', 'bounce' (base + bounce channels), 'raytrace' (base + ray-tracing channels), 'all',
    or a comma-separated list of channel names."""
    names = FEATURE_SETS.get(spec) or tuple(n.strip() for n in spec.split(",") if n.strip())
    bad = [n for n in names if n not in ALL_FEATURE_NAMES]
    if bad or len(set(names)) != len(names):
        raise ValueError(f"unknown or repeated feature names {bad or names}; choose from {ALL_FEATURE_NAMES}")
    return tuple(names)


# ---------------------------------------------------------------------------
# geometry

def _grid(H, W, device):
    rows = torch.arange(H, device=device, dtype=torch.float32)
    cols = torch.arange(W, device=device, dtype=torch.float32)
    return rows, cols


def distance_3d(hm, tx_rc, tx_z, rx_height=RX_HEIGHT_M):
    """(B, H, W) TX antenna -> RX distance in metres. tx_rc (B, 2) float, tx_z (B,)."""
    B, H, W = hm.shape
    rows, cols = _grid(H, W, hm.device)
    dr = rows[None, :, None] - tx_rc[:, 0, None, None]
    dc = cols[None, None, :] - tx_rc[:, 1, None, None]
    dz = tx_z[:, None, None] - (hm + rx_height)
    return torch.sqrt(dr ** 2 + dc ** 2 + dz ** 2)


def fspl_db(d, f_hz):
    return 20 * torch.log10(d) + 20 * math.log10(f_hz) - 147.55


def _bilinear_batched(hm_flat, H, W, b_off, r, c):
    """Heights at fractional (r, c). hm_flat is hm.reshape(-1); b_off is b*H*W broadcastable."""
    r = r.clamp(0, H - 1)
    c = c.clamp(0, W - 1)
    r0 = r.floor().long().clamp(max=H - 2)
    c0 = c.floor().long().clamp(max=W - 2)
    fr, fc = r - r0, c - c0
    i00 = b_off + r0 * W + c0
    h00, h01 = hm_flat[i00], hm_flat[i00 + 1]
    h10, h11 = hm_flat[i00 + W], hm_flat[i00 + W + 1]
    top = h00 * (1 - fc) + h01 * fc
    bottom = h10 * (1 - fc) + h11 * fc
    return top * (1 - fr) + bottom * fr


@torch.no_grad()
def los_features(hm, tx_rc, tx_z, rx_height=RX_HEIGHT_M, max_elems=2 ** 25):
    """Batched lunar.physics.los_features. Returns (B, 5, H, W) in LOS_KEYS order.

    Matches the per-sample version exactly, including its per-sample number of
    line samples K = ceil(max horizontal distance), so features seen in
    training and at inference come from the same sampling.
    """
    hm = hm.float()
    B, H, W = hm.shape
    dev = hm.device
    rows_all, cols = _grid(H, W, dev)
    r0 = tx_rc[:, 0].float()
    c0 = tx_rc[:, 1].float()
    horiz_all = torch.hypot(rows_all[None, :, None] - r0[:, None, None],
                            cols[None, None, :] - c0[:, None, None])           # (B, H, W)
    K = torch.ceil(horiz_all.flatten(1).amax(1)).clamp(min=2).long()             # (B,)
    Kmax = int(K.max())
    k_idx = torch.arange(1, Kmax, device=dev)                                    # (Kmax-1,)
    Kf = K.float()[:, None, None, None]
    t = k_idx.float()[None, None, None, :] / Kf                                  # (B,1,1,Kmax-1)
    valid_k = k_idx[None, None, None, :] < K[:, None, None, None]                # k in 1..K-1

    hm_flat = hm.reshape(-1)
    b_off = (torch.arange(B, device=dev) * H * W)[:, None, None, None]
    chunk = max(1, min(H, max_elems // max(1, B * W * Kmax)))
    out = {k: [] for k in LOS_KEYS}
    for s in range(0, H, chunk):
        e = min(H, s + chunk)
        rows = rows_all[s:e][None, :, None, None]                                # (1,h,1,1)
        rr = r0[:, None, None, None] + (rows - r0[:, None, None, None]) * t
        cc = c0[:, None, None, None] + (cols[None, None, :, None] - c0[:, None, None, None]) * t
        ter = _bilinear_batched(hm_flat, H, W, b_off, rr, cc)                    # (B,h,W,Kmax-1)
        zrx = (hm[:, s:e] + rx_height)[..., None]
        zline = tx_z[:, None, None, None] + (zrx - tx_z[:, None, None, None]) * t
        under = ter - zline
        blk = (under > 0) & valid_k
        under = torch.where(valid_k, under, torch.full_like(under, -float("inf")))
        horiz = horiz_all[:, s:e]
        n_blk = blk.sum(-1)
        any_blk = n_blk > 0
        Kb = K[:, None, None]
        first = torch.where(blk, k_idx, Kb[..., None]).amin(-1).float() / Kb
        last = torch.where(blk, k_idx, torch.zeros_like(k_idx)).amax(-1).float() / Kb
        zero = torch.zeros_like(horiz)
        out["blocked_m"].append(n_blk.float() / Kb * horiz)
        out["n_bumps"].append(((blk[..., 1:] & ~blk[..., :-1]).sum(-1) + blk[..., 0].long()).float())
        out["max_depth"].append(under.amax(-1))
        out["d_tx_first"].append(torch.where(any_blk, first * horiz, zero))
        out["d_last_rx"].append(torch.where(any_blk, (1 - last) * horiz, zero))
    return torch.stack([torch.cat(out[k], 1) for k in LOS_KEYS], 1)


def formula_db(los, d3, weights):
    """Batched lunar.formula.LosFormula.predict for one band.

    los (B, 5, H, W) from los_features, d3 (B, H, W), weights tensor (len(TERMS),).
    Returns the extra loss on top of FSPL, in dB.
    """
    blocked_m, n_bumps, max_depth, d_tx_first, d_last_rx = los.float().unbind(1)
    blocked = (n_bumps > 0).float()
    lit = 1.0 - blocked
    logd = torch.log10(d3.float().clamp(min=1.0))
    cols = [
        lit,
        lit * torch.log1p((-max_depth).clamp(min=0.0)),
        lit * logd,
        blocked,
        blocked * torch.log1p(blocked_m),
        blocked * (n_bumps == 2).float(),
        blocked * (n_bumps >= 3).float(),
        blocked * torch.log1p(max_depth.clamp(min=0.0)),
        blocked * torch.log1p(d_last_rx),
        blocked * torch.log1p(d_tx_first),
        blocked * logd,
    ]
    assert len(cols) == len(TERMS)
    X = torch.stack(cols, -1)
    return X @ weights.float()


# ---------------------------------------------------------------------------
# full input stack

def _signed_log(x):
    return torch.sign(x) * torch.log1p(x.abs())


@torch.no_grad()
def input_features(hm, tx_rc, tx_z, formula_w, hm_range, names=FEATURE_NAMES, bounce_cfg=None, bounce=None,
                   *, tx_agl=None, tx_frame="pixel", rt_cfg=None, rt=None):
    """Model inputs for a batch: the channels in `names`, in that order.

    hm         (B, H, W) metres above tile minimum (not normalized)
    tx_rc      (B, 2) TX pixel (row, col)
    tx_z       (B,) antenna z in the heightmap frame
    formula_w  {band: (len(TERMS),) tensor} fitted formula weights
    hm_range   (lo, hi) from metadata["heightmap_range_m"]
    names      channel names from ALL_FEATURE_NAMES (default: the base set)
    bounce_cfg overrides of lunar.bounce.BOUNCE_DEFAULTS (bounce channels only)
    bounce     optional precomputed lunar.bounce.bounce_features output (B, 6, H, W) for these
               samples (scripts/cache_features.py); computed here when None
    tx_agl     (B,) antenna height above ground (ray-tracing channels only)
    tx_frame   TX coordinate convention for every channel except the ray-tracing ones (see
               tx_in_frame); the ray-tracing channels use rt_cfg["tx_frame"]
    rt_cfg     lunar.rtfeat settings (default_rt_cfg() when None)
    rt         optional precomputed lunar.rtfeat.raytrace_features output for these samples

    Returns x (B, len(names), H, W), and the formula predictions in dB
    {band: (B, H, W)}. Bounce channels are computed only when requested.
    """
    hm = hm.float()
    B, H, W = hm.shape
    dev = hm.device
    tx_idx = tx_rc.float()
    tx_rc = tx_in_frame(tx_idx, H, W, tx_frame)
    tx_z = tx_z.float()
    rows, cols = _grid(H, W, dev)
    dr = rows[None, :, None] - tx_rc[:, 0, None, None]
    dc = cols[None, None, :] - tx_rc[:, 1, None, None]
    horiz = torch.hypot(dr, dc)

    d3 = distance_3d(hm, tx_rc, tx_z)
    los = los_features(hm, tx_rc, tx_z)
    blocked_m, n_bumps, max_depth, d_tx_first, d_last_rx = los.unbind(1)

    formula = {b: fspl_db(d3, FREQ_HZ[b]) + formula_db(los, d3, formula_w[b]) for b in BANDS}

    lo, hi = hm_range
    onehot = ((dr.abs() < 0.5) & (dc.abs() < 0.5)).float()
    blob = torch.exp(-(horiz ** 2) / (2 * 3.0 ** 2))
    elev = torch.atan2(hm + RX_HEIGHT_M - tx_z[:, None, None], horiz.clamp(min=1.0))

    # terrain gradient (central differences, 1 m pixels) and its relation to the TX direction
    hp = F.pad(hm[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    gy = (hp[:, 2:, 1:-1] - hp[:, :-2, 1:-1]) / 2
    gx = (hp[:, 1:-1, 2:] - hp[:, 1:-1, :-2]) / 2
    ur = -dr / horiz.clamp(min=1.0)                          # unit vector from RX towards TX
    uc = -dc / horiz.clamp(min=1.0)
    slope_to_tx = gy * ur + gx * uc                          # >0: ground rises towards the TX
    slope_mag = torch.hypot(gx, gy)
    # surface normal n = (-gy, -gx, 1)/|.|; direction to TX v = (dr', dc', dz)/|.|
    vz = tx_z[:, None, None] - (hm + RX_HEIGHT_M)
    vnorm = torch.sqrt(dr ** 2 + dc ** 2 + vz ** 2).clamp(min=1e-3)
    nnorm = torch.sqrt(gx ** 2 + gy ** 2 + 1)
    facing = ((-gy) * (-dr) + (-gx) * (-dc) + vz) / (vnorm * nnorm)

    feats = [
        (hm - lo) / (hi - lo),
        (hm - tx_z[:, None, None]) / 10.0,
        onehot,
        blob,
        torch.log10(d3.clamp(min=1.0)) - 2.0,
        elev,
        (n_bumps == 0).float(),
        torch.log1p(blocked_m) / 3.0,
        n_bumps.clamp(max=8) / 4.0,
        _signed_log(max_depth) / 2.0,
        torch.log1p(d_tx_first) / 4.0,
        torch.log1p(d_last_rx) / 4.0,
        slope_to_tx,
        slope_mag,
        facing,
        (formula["415"] - FORMULA_CENTER) / FORMULA_SCALE,
        (formula["58"] - FORMULA_CENTER) / FORMULA_SCALE,
    ]
    assert len(feats) == len(FEATURE_NAMES)
    chans = dict(zip(FEATURE_NAMES, feats))
    if any(n in BOUNCE_NAMES for n in names):
        bf = (bounce_features(hm, tx_rc, tx_z, bounce_cfg) if bounce is None else bounce.float()).unbind(1)
        b = dict(zip(BOUNCE_KEYS, bf))
        for k in ("lamb_db", "lamb_max_db", "spec_db", "spec_max_db"):
            chans[f"bounce_{k}"] = (b[k] - FORMULA_CENTER) / FORMULA_SCALE
        chans["bounce_n_vis"] = torch.log1p(b["n_vis"]) / 4.0
        chans["bounce_d_near"] = torch.log1p(b["d_near"]) / 3.0 - 1.0
    if any(n in RT_NAMES for n in names):
        if rt is None:
            rt = raytrace_features(hm, tx_idx, tx_z, tx_agl, rt_cfg or default_rt_cfg())
        for k, v in zip(RT_KEYS, rt.float().unbind(1)):
            if k == "n_cross":
                chans["rt_n_cross"] = torch.log1p(v) / 2.0
            elif k.startswith("slab_db"):
                chans[f"rt_{k}"] = v / FORMULA_SCALE
            else:                                    # pathloss in dB, like the formula channels
                chans[f"rt_{k}"] = (v - FORMULA_CENTER) / FORMULA_SCALE
    x = torch.stack([chans[n] for n in names], 1)
    return x, formula


# ---------------------------------------------------------------------------
# dihedral (D4) symmetry: 4 rotations x optional transpose

def d4_apply(x, k):
    """Apply group element k in 0..7 to the last two dims of x (square maps)."""
    if k >= 4:
        x = x.transpose(-1, -2)
    return torch.rot90(x, k % 4, dims=(-2, -1))


def d4_invert(x, k):
    x = torch.rot90(x, -(k % 4), dims=(-2, -1))
    if k >= 4:
        x = x.transpose(-1, -2)
    return x


def d4_point(rc, k, n):
    """Where pixel (row, col) ends up under d4_apply(., k) on an n x n map. rc (B, 2)."""
    r, c = rc[:, 0], rc[:, 1]
    if k >= 4:
        r, c = c, r
    for _ in range(k % 4):          # torch.rot90 (counter-clockwise): (r, c) -> (n-1-c, r)
        r, c = n - 1 - c, r
    return torch.stack([r, c], 1)
