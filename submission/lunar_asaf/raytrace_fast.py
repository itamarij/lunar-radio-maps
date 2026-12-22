"""Faster lunar.raytrace mechanisms + lunar.rtfeat channels for one map, on the GPU end to end.

Same physics and, by default, the same output as lunar.rtfeat.map_features (up to float
rounding); scripts/bench_raytrace.py checks every channel and times both. What changes:

  * every straight-line pass (pixel centre, the subpixel receivers, the TX -> ground pass for
    through-terrain lighting) runs as one batched computation instead of separate Python loops
  * scattering computes each patch chunk's geometry once and reuses it for the second bounce
  * the channels are built in torch on the GPU (no numpy round trip); the result stays on the GPU

Optional approximations (off by default, change the output): angles=512 for the viewsheds
(raytrace uses 1024) and scat2=False (skip the second bounce; its fitted gains are ~e^-11 and
e^-15, and the channel reads PL_CAP everywhere).
"""

import math

import numpy as np
import torch

from .physics import RX_HEIGHT_M, _bilinear
from .raytrace import SCATTERING, gaussian_blur, normals, pl_offset_db, polar_visibility, te_share, tx_position
from .rtfeat import PL_CAP, RT_BANDS, _tables


@torch.no_grad()
def crossing_loss_multi(hm_t, grads, tx, tables, sets, samples_per_m=1.0, max_cross=8, max_elems=2 ** 25):
    """lunar.raytrace.crossing_loss for several line sets at once.

    sets: list of (rx_shift, target_h). Returns n_cross (S, H, W) and {band: slab loss dB (S, H, W)}.
    """
    gr_t, gc_t = grads
    dev = hm_t.device
    H, W = hm_t.shape
    r0, c0, z0 = tx
    S = len(sets)
    ra = torch.arange(H, device=dev, dtype=torch.float32)
    ca = torch.arange(W, device=dev, dtype=torch.float32)
    horiz = torch.hypot(ra[:, None] - r0, ca[None, :] - c0)
    K = max(int(math.ceil(float(horiz.max()) * samples_per_m)), 2)
    t = torch.cat([torch.zeros(1, device=dev), torch.arange(1, K, device=dev, dtype=torch.float32) / K,
                   torch.ones(1, device=dev)])
    shifts = torch.tensor([s[0] for s in sets], device=dev, dtype=torch.float32)        # (S, 2)
    th = torch.tensor([s[1] for s in sets], device=dev, dtype=torch.float32)            # (S,)
    shifted = (shifts != 0).any(1)
    chunk = max(1, min(H, max_elems // (S * W * (K + 1))))
    n_cross = torch.empty(S, H, W, device=dev)
    loss = {b: torch.empty(S, H, W, device=dev) for b in tables}
    pos = torch.arange(K, device=dev, dtype=torch.float32)
    for s in range(0, H, chunk):
        e = min(H, s + chunk)
        R = ra[s:e, None].expand(-1, W)[None] + shifts[:, 0, None, None]                # (S, h, W)
        Cc = ca[None, :].expand(e - s, -1)[None] + shifts[:, 1, None, None]
        rx_z = torch.where(shifted[:, None, None], _bilinear(hm_t, R, Cc), hm_t[s:e][None]) + th[:, None, None]
        under = _bilinear(hm_t, r0 + (R[..., None] - r0) * t, c0 + (Cc[..., None] - c0) * t) \
            - (z0 + (rx_z[..., None] - z0) * t)
        under[..., 0] = -1.0
        under[..., -1] = -1.0
        u0, u1 = under[..., :-1], under[..., 1:]
        cross = (u0 > 0) != (u1 > 0)
        n_cross[:, s:e] = cross.sum(-1).float()
        m = min(max_cross, cross.shape[-1])
        key = cross.float() * (2.0 - pos / cross.shape[-1])
        val, idx = key.topk(m, dim=-1)
        real = val > 0
        g0, g1 = u0.gather(-1, idx), u1.gather(-1, idx)
        t0, t1 = t[:-1][idx], t[1:][idx]
        tc = t0 + (t1 - t0) * (g0 / (g0 - g1 + 1e-12)).clamp(0, 1)
        rc = r0 + (R[..., None] - r0) * tc
        cc = c0 + (Cc[..., None] - c0) * tc
        gr, gc = _bilinear(gr_t, rc, cc), _bilinear(gc_t, rc, cc)
        n = torch.stack([-gr, -gc, torch.ones_like(gr)], -1)
        n = n / n.norm(dim=-1, keepdim=True)
        k = torch.stack([R - r0, Cc - c0, rx_z - z0], -1)
        k = (k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6))[..., None, :].expand_as(n)
        cos_i = (n * k).sum(-1).abs()
        f_te = te_share(k, n)
        for b, tab in tables.items():
            lin = tab.power(cos_i, f_te, "T")
            loss[b][:, s:e] = torch.where(real, -10 * torch.log10(lin), torch.zeros_like(lin)).sum(-1)
    return n_cross, loss


@torch.no_grad()
def scatter_power_fast(hm_t, geo, tx, tables, block=16, src_h=0.5, ground_h=0.1, src_chunk=64, tau=None,
                       angles=1024, scat2=True):
    """lunar.raytrace.scatter_power with the per-chunk geometry computed once (reused for the second
    bounce). Same returns: {band: {"scat", "scat2", "thru"}}."""
    n, area = geo["n"], geo["area"]
    dev = hm_t.device
    H, W = hm_t.shape
    r0, c0, z0 = tx
    ra = torch.arange(H, device=dev, dtype=torch.float32)
    ca = torch.arange(W, device=dev, dtype=torch.float32)
    P = torch.stack([ra[:, None].expand(H, W), ca[None, :].expand(H, W), hm_t], -1)
    to_tx = torch.tensor([r0, c0, z0], device=dev) - P
    d1 = to_tx.norm(dim=-1).clamp_min(0.5)
    u_in = to_tx / d1[..., None]
    facing = (n * u_in).sum(-1)
    lit = polar_visibility(hm_t, torch.tensor([[r0, c0, z0]], device=dev), ground_h, n_ang=angles)[0] * (facing > 0)
    cos_i = facing.clamp(0, 1)
    geo_w = lit * area * cos_i / d1 ** 2
    f_te = te_share(-u_in, n)
    s2 = SCATTERING ** 2

    def pool(x):
        return torch.nn.functional.avg_pool2d(x[None, None], block, block)[0, 0] * block * block

    gw = pool(geo_w).flatten()
    lit_patch = gw > gw.max().clamp_min(1e-30) * 1e-4
    cnt = float(block * block)
    pr = torch.where(lit_patch, pool(geo_w * P[..., 0]).flatten() / gw.clamp_min(1e-30), pool(P[..., 0]).flatten() / cnt)
    pc = torch.where(lit_patch, pool(geo_w * P[..., 1]).flatten() / gw.clamp_min(1e-30), pool(P[..., 1]).flatten() / cnt)
    pz = _bilinear(hm_t, pr, pc)
    src = torch.stack([pr, pc, pz + src_h], -1)
    n_src = src.shape[0]
    w1 = {}
    for b, tab in tables.items():
        illum = geo_w if tau is None else area * cos_i * (facing > 0) / d1 ** 2 * tau[b]
        w = illum * tab.power(cos_i, f_te, "R") * s2
        w1[b] = torch.stack([pool(w * n[..., j]).flatten() for j in range(3)], -1)
    soften2 = (block / 2) ** 2
    zero = torch.zeros_like(hm_t)
    out = {b: {"scat": zero.clone(), "scat2": zero.clone(), "thru": zero.clone()} for b in tables}
    inc = {b: zero.clone() for b in tables}
    rx = torch.stack([ra[:, None].expand(H, W), ca[None, :].expand(H, W), hm_t + RX_HEIGHT_M], -1)
    kept = []                                                     # (vis, uhat, spread) per chunk, for scat2
    for s in range(0, n_src, src_chunk):
        sc = src[s:s + src_chunk]
        vis = polar_visibility(hm_t, sc, RX_HEIGHT_M + src_h, n_ang=angles)
        v = rx[None] - torch.stack([sc[:, 0], sc[:, 1], sc[:, 2] - src_h], -1)[:, None, None, :]
        d2sq = (v ** 2).sum(-1)
        uhat = v / d2sq.sqrt()[..., None].clamp_min(1e-3)
        spread = 1.0 / (math.pi * (d2sq + soften2))
        cos_q = (-(uhat * n[None]).sum(-1)).clamp_min(0)
        for b, tab in tables.items():
            cos_o = (uhat * w1[b][s:s + src_chunk][:, None, None, :]).sum(-1).clamp_min(0)
            e = cos_o * spread
            ve = vis * e
            out[b]["scat"] += ve.sum(0)
            out[b]["thru"] += ((1 - vis) * e).sum(0)        # not e - ve: that cancels badly when vis ~ 1
            if scat2:
                r_avg = 0.5 * (tab.lookup(cos_q, 0) + tab.lookup(cos_q, 1))
                inc[b] += (ve * cos_q * r_avg).sum(0)
        if scat2:
            kept.append((s, vis, uhat, spread))
    if scat2:
        for b in tables:
            w2 = inc[b] * area * s2
            n2 = torch.stack([pool(w2 * n[..., j]).flatten() for j in range(3)], -1)
            for s, vis, uhat, spread in kept:
                cos_o = (uhat * n2[s:s + vis.shape[0]][:, None, None, :]).sum(-1).clamp_min(0)
                out[b]["scat2"] += (vis * cos_o * spread).sum(0)
    return out


@torch.no_grad()
def map_features_fast(hm, tx, tx_z, tx_agl, cfg, device, angles=1024, scat2=True):
    """lunar.rtfeat.map_features, faster. hm (H, W) numpy or tensor. Returns (len(RT_KEYS), H, W)
    float32 tensor on `device`."""
    tables = _tables(device)
    hm_t = torch.tensor(np.array(hm, dtype=np.float32), device=device) if not torch.is_tensor(hm) \
        else hm.to(device=device, dtype=torch.float32)
    H, W = hm_t.shape
    n, area, gr, gc = normals(hm_t)
    txp = (*tx_position(tx, (H, W), cfg["tx_frame"]), float(tx_z))
    ra = torch.arange(H, device=device, dtype=torch.float32)
    ca = torch.arange(W, device=device, dtype=torch.float32)
    horiz = torch.hypot(ra[:, None] - txp[0], ca[None, :] - txp[1])
    d3 = torch.sqrt(horiz ** 2 + (txp[2] - hm_t - RX_HEIGHT_M) ** 2).clamp_min(0.5)

    sub = cfg["subpixel"]
    offs = ((torch.arange(sub, dtype=torch.float32) + 0.5) / sub - 0.5).tolist() if sub > 1 else []
    shifts = [(dr, dc) for dr in offs for dc in offs]
    sets = [((0.0, 0.0), RX_HEIGHT_M)] + [(sh, RX_HEIGHT_M) for sh in shifts]
    if cfg["tx_thru"]:
        sets.append(((0.0, 0.0), 0.1))
    nc, sd = crossing_loss_multi(hm_t, (gr, gc), txp, tables, sets)
    n_cross, slab_db = nc[0], {b: sd[b][0] for b in tables}
    if sub > 1:
        p_dir = {b: torch.zeros_like(d3) for b in tables}
        for j, (dr, dc) in enumerate(shifts, start=1):
            rz = _bilinear(hm_t, ra[:, None].expand(H, W) + dr, ca[None, :].expand(H, W) + dc) + RX_HEIGHT_M
            dd = ((ra[:, None] + dr - txp[0]) ** 2 + (ca[None, :] + dc - txp[1]) ** 2 + (txp[2] - rz) ** 2)
            for b in tables:
                p_dir[b] += 10 ** (-sd[b][j] / 10) / dd.clamp_min(0.25)
        p_dir = {b: p_dir[b] / sub ** 2 for b in tables}
    else:
        p_dir = {b: 10 ** (-slab_db[b] / 10) / d3 ** 2 for b in tables}
    blur = cfg["blur"]
    if blur:
        sig = blur if isinstance(blur, dict) else {b: blur for b in tables}
        p_dir = {b: gaussian_blur(p_dir[b], sig.get(b, 0.0)) for b in tables}
    tau = {b: 10 ** (-sd[b][-1] / 10) for b in tables} if cfg["tx_thru"] else None
    scat = scatter_power_fast(hm_t, {"n": n, "area": area}, txp, tables, block=cfg["block"], src_h=cfg["src_h"],
                              tau=tau, angles=angles, scat2=scat2)
    # flat-ground two-ray reflection (lunar.raytrace.ground_reflection_power)
    h = float(tx_agl) + RX_HEIGHT_M
    dr2 = horiz ** 2 + h ** 2
    cos_g = h / dr2.sqrt()
    p_spec = {b: torch.where(n_cross == 0, (1 - SCATTERING ** 2) * tables[b].lookup(cos_g, 1) / dr2,
                             torch.zeros_like(dr2)) for b in tables}

    def to_db(p, b):
        return (pl_offset_db(b) - 10 * torch.log10(p.clamp_min(1e-30))).clamp(max=PL_CAP)

    out = []
    for b in RT_BANDS:
        for p in (p_dir[b], scat[b]["scat"], scat[b]["scat2"], scat[b]["thru"], p_spec[b]):
            out.append(to_db(p, b))
        out.append(slab_db[b].clamp(max=PL_CAP))
    out.append(n_cross)
    floor = 1.0 / d3 ** 2
    acc = torch.float32 if hm_t.device.type == "mps" else torch.float64      # MPS has no float64
    for b in RT_BANDS:
        g = torch.tensor(cfg["log_gains"][b], dtype=torch.float64).exp().tolist()
        comps = (p_dir[b], scat[b]["scat"], scat[b]["scat2"], scat[b]["thru"], p_spec[b], floor)
        tot = sum(gi * c.to(acc) for gi, c in zip(g, comps))
        out.append(to_db(tot, b).float())
    return torch.stack(out).float()
