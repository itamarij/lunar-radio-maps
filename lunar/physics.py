"""Radio physics that does not need the ray tracer."""

import os
import warnings

import numpy as np
import torch

# Both values match data/metadata.json. scripts/eval_fspl.py checks that.
FREQ_HZ = {"415": 415e6, "58": 5.775e9}
RX_HEIGHT_M = 1.0                       # receivers sit 1 m above the ground


def distance_3d(hm, tx, tx_z, rx_height=RX_HEIGHT_M):
    """Straight-line distance in meters from the TX antenna to every RX point.

    hm    heightmap (H, W) in meters; one pixel is 1 m
    tx    (row, col) of the transmitter
    tx_z  antenna height in the heightmap's frame, from <split>_tx_heights.csv
    """
    rows, cols = np.indices(hm.shape)
    r0, c0 = tx
    dz = tx_z - (hm + rx_height)
    return np.sqrt((rows - r0) ** 2 + (cols - c0) ** 2 + dz ** 2)


def fspl_db(d_m, f_hz):
    """Free-space pathloss in dB between isotropic antennas.

    -10*log10((c / (4*pi*d*f))**2) = 20*log10(d) + 20*log10(f) - 147.55
    """
    return 20 * np.log10(d_m) + 20 * np.log10(f_hz) - 147.55


# --- line of sight ------------------------------------------------------------

LOS_FEATURES = ("blocked_m", "n_bumps", "max_depth", "d_tx_first", "d_last_rx")


def _fast(fn):
    """fn compiled with torch.compile on a GPU, which fuses its chain of elementwise ops into a few
    kernels (about 10x less memory traffic). Plain PyTorch on CPU, or with LUNAR_COMPILE=0.
    Callers keep shapes fixed across maps (padding where needed) and pass per-map numbers as
    tensors, so it compiles once per call site instead of once per map."""
    state = {"compiled": torch.compile(fn, dynamic=False) if os.environ.get("LUNAR_COMPILE", "1") != "0" else None}

    def call(*args):
        c = state["compiled"]
        if c is not None and args[0].device.type != "cpu":
            try:
                return c(*args)
            except Exception as e:            # no working compiler on this machine: plain PyTorch from now on
                warnings.warn(f"torch.compile failed for {fn.__name__} ({type(e).__name__}: {e}); "
                              "falling back to plain PyTorch")
                state["compiled"] = None
        return fn(*args)
    call.__doc__ = fn.__doc__
    return call


def _sample(img, g):
    """Bilinear lookup on img (H, W) or (C, H, W) at grid_sample coordinates g (..., 2): x = column
    and y = row, both scaled to [-1, 1] across the map. Outside the map takes the nearest edge value.
    Returns (...) or (C, ...). grid_sample is about 10x faster than indexing on the GPU."""
    im = img[None, None] if img.dim() == 2 else img[None]
    out = torch.nn.functional.grid_sample(im, g.reshape(1, 1, -1, 2), mode="bilinear", padding_mode="border",
                                          align_corners=True)[0, :, 0]
    return out.reshape(g.shape[:-1]) if img.dim() == 2 else out.reshape(-1, *g.shape[:-1])


def _line_grid(shape, r0, c0, R, C, t):
    """grid_sample coordinates of the points r0 + (R - r0) * t, c0 + (C - c0) * t: lines from
    (r0, c0) to every (R, C), at fractions t (K,). Returns (*R.shape, K, 2), built in one pass."""
    H, W = shape
    sy, sx = 2.0 / (H - 1), 2.0 / (W - 1)
    a = torch.tensor([c0 * sx - 1, r0 * sy - 1], device=t.device, dtype=torch.float32)
    b = torch.stack(torch.broadcast_tensors((C - c0) * sx, (R - r0) * sy), -1)
    return torch.addcmul(a, b[..., None, :], t[:, None])


def _bilinear(hm_t, r, c):
    """Terrain height at fractional (row, col) positions, bilinear between pixels.
    Positions outside the map take the nearest edge value. hm_t can also be (C, H, W)."""
    H, W = hm_t.shape[-2:]
    r, c = torch.broadcast_tensors(r, c)
    return _sample(hm_t, torch.stack([c * (2.0 / (W - 1)) - 1, r * (2.0 / (H - 1)) - 1], -1))


@_fast
def _los_chunk(hm_t, g, rx_z, horiz, t, pad, k_idx, K, tx_z):
    """los_features for a block of rows: g (rows, W, Kp - 1, 2) sample grid, pad marks padding."""
    under = (_sample(hm_t, g) - (tx_z + (rx_z[..., None] - tx_z) * t)).masked_fill(pad, -1e9)
    blk = under > 0
    n_blk = blk.sum(-1)
    any_blk = n_blk > 0
    first = torch.where(blk, k_idx, K).amin(-1) / K
    last = torch.where(blk, k_idx, torch.zeros_like(k_idx)).amax(-1) / K
    zero = torch.zeros_like(horiz)
    return (n_blk.float() / K * horiz,
            ((blk[..., 1:] & ~blk[..., :-1]).sum(-1) + blk[..., 0].long()).float(),
            under.amax(-1),
            torch.where(any_blk, first * horiz, zero),
            torch.where(any_blk, (1 - last) * horiz, zero))


@torch.no_grad()
def los_features(hm, tx, tx_z, rx_height=RX_HEIGHT_M, device="cpu",
                 samples_per_m=1.0, chunk_rows=64):
    """Line-of-sight features of the straight TX->RX line, for every pixel.

    The line from the antenna (tx, tx_z) to the receiver (1 m above each pixel) is
    sampled about once per meter, and the terrain under each sample is
    interpolated. A sample is "under" when the terrain is above the line.

    Returns float32 (H, W) arrays:
      blocked_m   horizontal meters of the line that run under the terrain
      n_bumps     number of separate underground stretches (0 = line of sight)
      max_depth   most the terrain rises above the line, in meters;
                  negative = clearance of the closest approach when in line of sight
      d_tx_first  horizontal meters from the TX to the first blockage (0 if clear)
      d_last_rx   horizontal meters from the last blockage to the RX (0 if clear)
    """
    hm_t = torch.as_tensor(np.ascontiguousarray(hm, dtype=np.float32), device=device)
    H, W = hm_t.shape
    r0, c0 = tx
    rows_all = torch.arange(H, device=device, dtype=torch.float32)
    cols = torch.arange(W, device=device, dtype=torch.float32)
    horiz_all = torch.hypot(rows_all[:, None] - r0, cols[None, :] - c0)
    K = max(int(np.ceil(float(horiz_all.max()) * samples_per_m)), 2)
    # pad to one length for every map (the compiled kernel keeps its shapes); padding is never under
    Kp = max(K, int(np.ceil(np.hypot(H, W) * samples_per_m)))
    k_idx = torch.arange(1, Kp, device=device, dtype=torch.float32)
    t = (k_idx / K).clamp(max=1.0)                                       # interior points, then padding
    pad = k_idx >= K
    Kt = torch.tensor(float(K), device=device)

    out = {name: [] for name in LOS_FEATURES}
    for s in range(0, H, chunk_rows):
        rows = rows_all[s:s + chunk_rows, None].expand(-1, W)
        g = _line_grid((H, W), r0, c0, rows, cols[None, :], t)
        res = _los_chunk(hm_t, g, hm_t[s:s + chunk_rows] + rx_height, horiz_all[s:s + chunk_rows], t, pad, k_idx, Kt,
                         torch.tensor(float(tx_z), device=device))
        for name, v in zip(LOS_FEATURES, res):
            out[name].append(v)
    return {name: torch.cat(v).cpu().numpy().astype(np.float32) for name, v in out.items()}
