"""One-bounce (terrain scattering) features from a lightweight ray tracer.

The ground truth has diffraction disabled, so a pixel that the TX cannot see
directly only receives energy that bounced off terrain the TX does see. These
features estimate that energy.

The terrain is cut into square patches (`stride` x `stride` m). A patch is a
scatterer when the TX sees its centre. For every lit scatterer, a viewshed
says which receivers (1 m above the ground) can see it, and each visible
receiver collects

    Lambertian (diffuse):  A cos(theta_i) * cos(theta_s)/pi               / (d1^2 d2^2)
    glossy (specular):     A cos(theta_i) * (m+2)/(2 pi) max(0, r.u)^m    / (d1^2 d2^2)

with A the patch's surface area, theta_i / theta_s the angles from the patch
normal to the TX / to the receiver, r the mirror direction of the incident
ray, u the direction to the receiver, d1 = |TX - patch|, d2 = |patch - RX|.
Both lobes integrate to 1 over the hemisphere, so the sum is a bistatic
radar-style power ratio; it becomes a pathloss in dB with the 415 MHz
isotropic aperture lambda^2 / (4 pi) and an unknown (constant) reflectivity
left out. Values are comparable to the formula map up to that constant.

Viewsheds use a radial horizon sweep. Around each viewpoint the terrain is
resampled on a polar grid (`angles` directions x 1 m radial steps); along a
ray a target is visible when its elevation slope is at least the running
maximum (torch.cummax) of the terrain slopes before it. Receivers then read
the polar visibility back with bilinear interpolation. Everything is batched
tensor code, run in chunks of viewpoints.
"""

import math

import torch
import torch.nn.functional as F

from .physics import FREQ_HZ, RX_HEIGHT_M

C_LIGHT = 299_792_458.0
BOUNCE_KEYS = ("lamb_db", "lamb_max_db", "spec_db", "spec_max_db", "n_vis", "d_near")
BOUNCE_DEFAULTS = dict(stride=4, angles=512, spec_exp=32.0, eps=0.25, min_d=None, pl_cap=200.0)
_OUTSIDE = -1e4          # terrain height outside the map: never blocks


def _bilinear(hm_flat, H, W, b_off, r, c):
    """Heights at fractional (r, c), clamped to the map. b_off = batch index * H * W."""
    r = r.clamp(0, H - 1)
    c = c.clamp(0, W - 1)
    r0 = r.floor().long().clamp(max=H - 2)
    c0 = c.floor().long().clamp(max=W - 2)
    fr, fc = r - r0, c - c0
    i00 = b_off + r0 * W + c0
    h00, h01 = hm_flat[i00], hm_flat[i00 + 1]
    h10, h11 = hm_flat[i00 + W], hm_flat[i00 + W + 1]
    return (h00 * (1 - fc) + h01 * fc) * (1 - fr) + (h10 * (1 - fc) + h11 * fc) * fr


def polar_visibility(hm, b_idx, vp, target_h, angles, n_rad):
    """Viewsheds on a polar grid.

    hm (B, H, W); b_idx (N,) map of each viewpoint; vp (N, 3) viewpoint (row, col, z).
    Returns (N, angles, n_rad) float, 1 where a target `target_h` m above the
    terrain at radius k+1 m along direction a is visible from the viewpoint.
    Direction a points along (cos, sin) of 2 pi a / angles in (row, col).
    """
    B, H, W = hm.shape
    dev = hm.device
    th = torch.arange(angles, device=dev, dtype=torch.float32) * (2 * math.pi / angles)
    rad = torch.arange(1, n_rad + 1, device=dev, dtype=torch.float32)
    rr = vp[:, 0, None, None] + th.cos()[None, :, None] * rad          # (N, A, R)
    cc = vp[:, 1, None, None] + th.sin()[None, :, None] * rad
    inside = (rr >= 0) & (rr <= H - 1) & (cc >= 0) & (cc <= W - 1)
    b_off = (b_idx * H * W)[:, None, None]
    ter = _bilinear(hm.reshape(-1), H, W, b_off, rr, cc)
    ter = torch.where(inside, ter, torch.full_like(ter, _OUTSIDE))
    z0 = vp[:, 2, None, None]
    slope = (ter - z0) / rad
    horizon = torch.cummax(slope, -1).values
    horizon = F.pad(horizon[..., :-1], (1, 0), value=-float("inf"))     # max over strictly closer samples
    # samples off the map are never receivers; marking them visible keeps the bilinear read-back
    # of receivers near the edge from being pulled towards "hidden"
    return (((ter + target_h - z0) / rad >= horizon) | ~inside).float()


def sample_polar(vis, dr, dc):
    """Read polar visibility at offsets (dr, dc) from each viewpoint.

    vis (N, A, R) from polar_visibility; dr, dc (N, P). Bilinear in angle
    (periodic) and radius. Points within 1 m of the viewpoint count as visible.
    """
    N, A, R = vis.shape
    rho = torch.hypot(dr, dc)
    a = torch.atan2(dc, dr).remainder(2 * math.pi) * (A / (2 * math.pi))
    k = (rho - 1).clamp(0, R - 1)
    a0 = a.floor().long()
    fa = a - a0
    a0 = a0.remainder(A)
    a1 = (a0 + 1).remainder(A)
    k0 = k.floor().long().clamp(max=R - 2)
    fk = k - k0
    flat = vis.reshape(N, -1)

    def g(ai, ki):
        return torch.gather(flat, 1, ai * R + ki)

    v = (g(a0, k0) * (1 - fk) + g(a0, k0 + 1) * fk) * (1 - fa) + (g(a1, k0) * (1 - fk) + g(a1, k0 + 1) * fk) * fa
    return torch.where(rho < 1, torch.ones_like(v), v)


def _patches(hm, stride):
    """Scatterer patches: centre (row, col), centre height, mean gradient, all (B, S)."""
    B, H, W = hm.shape
    hp = F.pad(hm[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    gy = (hp[:, 2:, 1:-1] - hp[:, :-2, 1:-1]) / 2                     # dh/drow
    gx = (hp[:, 1:-1, 2:] - hp[:, 1:-1, :-2]) / 2                     # dh/dcol
    pool = lambda t: F.avg_pool2d(t[:, None], stride)[:, 0].flatten(1)
    h, gy, gx = pool(hm), pool(gy), pool(gx)
    n_r, n_c = H // stride, W // stride
    pr = torch.arange(n_r, device=hm.device, dtype=torch.float32) * stride + (stride - 1) / 2
    pc = torch.arange(n_c, device=hm.device, dtype=torch.float32) * stride + (stride - 1) / 2
    pr, pc = torch.meshgrid(pr, pc, indexing="ij")
    return pr.flatten().expand(B, -1), pc.flatten().expand(B, -1), h, gy, gx


@torch.no_grad()
def bounce_features(hm, tx_rc, tx_z, cfg=None, rx_height=RX_HEIGHT_M, max_elems=2 ** 27):
    """One-bounce features, (B, len(BOUNCE_KEYS), H, W) in BOUNCE_KEYS order.

    hm (B, H, W) metres; tx_rc (B, 2) TX pixel; tx_z (B,) antenna z.
      lamb_db / spec_db          summed Lambertian / glossy bounce pathloss, dB (capped at pl_cap)
      lamb_max_db / spec_max_db  the strongest single scatterer's pathloss, dB
      n_vis                      number of lit scatterers the receiver sees
      d_near                     distance in metres to the nearest lit scatterer it sees
                                 (map diagonal when it sees none)
    """
    cfg = {**BOUNCE_DEFAULTS, **(cfg or {})}
    stride, angles, m_exp, eps = cfg["stride"], cfg["angles"], cfg["spec_exp"], cfg["eps"]
    min_d = cfg["min_d"] or float(stride)          # inside a patch the far-field formula blows up
    hm = hm.float()
    B, H, W = hm.shape
    dev = hm.device
    n_rad = math.ceil(math.hypot(H, W))
    tx_rc, tx_z = tx_rc.float(), tx_z.float()

    # scatterer patches and which of them the TX lights
    pr, pc, ph, gy, gx = _patches(hm, stride)                         # (B, S)
    ph = ph + eps
    tx_vp = torch.stack([tx_rc[:, 0], tx_rc[:, 1], tx_z], 1)
    vis_tx = polar_visibility(hm, torch.arange(B, device=dev), tx_vp, eps, angles, n_rad)
    lit = sample_polar(vis_tx, pr - tx_rc[:, :1], pc - tx_rc[:, 1:]) > 0.5

    # incidence: unit normal n ~ (-gy, -gx, 1); A cos(theta_i) = cell area * (-gy, -gx, 1) . u_in
    d1v = torch.stack([pr - tx_rc[:, :1], pc - tx_rc[:, 1:], ph - tx_z[:, None]], -1)   # TX -> patch
    d1 = d1v.norm(dim=-1).clamp(min=min_d)
    u_in = d1v / d1[..., None]
    nrm = torch.stack([-gy, -gx, torch.ones_like(gy)], -1)
    nrm = nrm / nrm.norm(dim=-1, keepdim=True)
    cos_i = -(u_in * nrm).sum(-1)                                     # u_in points into the surface
    area = stride ** 2 * torch.sqrt(1 + gx ** 2 + gy ** 2)
    lit = lit & (cos_i > 0)
    u_ref = u_in + 2 * cos_i[..., None] * nrm                         # mirror direction
    weight = area * cos_i / d1 ** 2                                   # (B, S) power reaching each patch

    b_idx, s_idx = lit.nonzero(as_tuple=True)                         # only lit scatterers do work
    rows = torch.arange(H, device=dev, dtype=torch.float32)
    cols = torch.arange(W, device=dev, dtype=torch.float32)
    rx_r = rows[:, None].expand(H, W).reshape(-1)
    rx_c = cols[None, :].expand(H, W).reshape(-1)
    rx_z = (hm + rx_height).reshape(B, -1)

    lamb = torch.zeros(B, H * W, device=dev)
    spec = torch.zeros(B, H * W, device=dev)
    lamb_max = torch.zeros(B, H * W, device=dev)
    spec_max = torch.zeros(B, H * W, device=dev)
    n_vis = torch.zeros(B, H * W, device=dev)
    d_near = torch.full((B, H * W), math.hypot(H, W), device=dev)
    spec_norm = (m_exp + 2) / (2 * math.pi)
    chunk = max(1, max_elems // (angles * n_rad + 16 * H * W))
    for s in range(0, len(b_idx), chunk):
        bi, si = b_idx[s:s + chunk], s_idx[s:s + chunk]
        vp = torch.stack([pr[bi, si], pc[bi, si], ph[bi, si]], 1)
        vis = polar_visibility(hm, bi, vp, rx_height, angles, n_rad)
        dr = rx_r[None] - vp[:, :1]
        dc = rx_c[None] - vp[:, 1:2]
        dz = rx_z[bi] - vp[:, 2:3]
        v = sample_polar(vis, dr, dc)                                 # (n, P)
        d2 = torch.sqrt(dr ** 2 + dc ** 2 + dz ** 2).clamp(min=min_d)
        n = nrm[bi, si]
        cos_s = ((dr * n[:, :1] + dc * n[:, 1:2] + dz * n[:, 2:3]) / d2).clamp(min=0)
        ur = u_ref[bi, si]
        cos_r = ((dr * ur[:, :1] + dc * ur[:, 1:2] + dz * ur[:, 2:3]) / d2).clamp(min=0)
        base = weight[bi, si][:, None] * v / d2 ** 2
        pl = base * cos_s / math.pi
        ps = base * spec_norm * cos_r ** m_exp
        lamb.index_add_(0, bi, pl)
        spec.index_add_(0, bi, ps)
        n_vis.index_add_(0, bi, (v * (cos_s > 0)).float())
        lamb_max.index_reduce_(0, bi, pl, "amax")
        spec_max.index_reduce_(0, bi, ps, "amax")
        dn = torch.where((v > 0.5) & (cos_s > 0), d2, torch.full_like(d2, math.hypot(H, W)))
        d_near.index_reduce_(0, bi, dn, "amin")

    lam = C_LIGHT / FREQ_HZ["415"]
    k_db = 10 * math.log10(lam ** 2 / (4 * math.pi) / (4 * math.pi))
    to_db = lambda p: (-(10 * torch.log10(p.clamp(min=1e-30)) + k_db)).clamp(max=cfg["pl_cap"])
    out = [to_db(lamb), to_db(lamb_max), to_db(spec), to_db(spec_max), n_vis, d_near]
    return torch.stack(out, 1).reshape(B, len(BOUNCE_KEYS), H, W)
