"""A lightweight copy of the mechanisms in the organizers' ray tracer (Sionna RT 1.1.0).

What Sionna does (read from its v1.1.0 source, radio_map_solver.py and radio_material.py):
  * A cell's value is the average of |h|^2 over the cell: powers of all rays add, no interference.
  * Every terrain hit is a 10 m slab (ITU-R P.2040). A ray either reflects specularly,
    scatters diffusely (share S^2 of the reflected power, Lambertian), or passes straight
    through with the slab transmission coefficient. Underground travel costs nothing extra.
  * No diffraction.

Here each mechanism becomes a power map in units of 1/m^2, on the same scale as free space
(1/d^2). Pathloss is then  20*log10(4*pi/lambda) - 10*log10(sum of powers).

  p_dir   straight line TX -> RX, times the slab transmission of every terrain crossing
  p_scat  single-bounce diffuse scattering from TX-lit ground the RX can see
  p_scat2 second diffuse bounce (reaches deep shadow)
  p_thru  single-bounce scattering from patches the RX cannot see (passes through terrain)
  p_spec  specular ground reflection for line-of-sight pixels (flat-ground two-ray)
"""

import math

import numpy as np
import torch

from .physics import FREQ_HZ, RX_HEIGHT_M, _bilinear, _fast, _sample

EPS0 = 8.8541878128e-12
C0 = 299_792_458.0
# nasa_lunar_regolith, from data/metadata.json (tests/test_raytrace.py checks they match)
EPS_R = 3.411
SIGMA = {"415": 0.0003562, "58": 0.009324}
THICKNESS_M = 10.0
SCATTERING = 0.632


def wavelength(band):
    return C0 / FREQ_HZ[band]


def pl_offset_db(band):
    """20*log10(4*pi/lambda): pathloss in dB = this - 10*log10(power in 1/m^2)."""
    return 20 * np.log10(4 * np.pi / wavelength(band))


def slab_coefficients(cos_t, band, d=THICKNESS_M):
    """Sionna's itu_coefficients_single_layer_slab in numpy. Returns R_te, R_tm, T_te, T_tm (complex)."""
    f = FREQ_HZ[band]
    eta = EPS_R - 1j * SIGMA[band] / (2 * np.pi * f * EPS0)
    lam = C0 / f
    cos_t = np.asarray(cos_t, dtype=np.float64)
    a = np.sqrt(eta - (1 - cos_t ** 2) + 0j)
    q = 2 * np.pi * d / lam * a
    r_te = (cos_t - a) / (cos_t + a)
    r_tm = (eta * cos_t - a) / (eta * cos_t + a)
    e1, e2 = np.exp(-1j * q), np.exp(-2j * q)
    den_te, den_tm = 1 - r_te ** 2 * e2, 1 - r_tm ** 2 * e2
    return (r_te * (1 - e2) / den_te, r_tm * (1 - e2) / den_tm,
            (1 - r_te ** 2) * e1 / den_te, (1 - r_tm ** 2) * e1 / den_tm)


class SlabTable:
    """|R|^2 and |T|^2 for TE and TM, tabulated over cos(incidence) for fast lookup on the GPU."""

    def __init__(self, band, device, n=8001):
        cos = np.linspace(0.0, 1.0, n)
        r_te, r_tm, t_te, t_tm = slab_coefficients(cos, band)
        tab = [np.abs(x) ** 2 for x in (r_te, r_tm, t_te, t_tm)]
        tab = np.stack(tab + [0.5 * (tab[0] + tab[1])])          # row 4: mean |R|^2 of TE and TM
        self.tab = torch.tensor(np.maximum(tab, 1e-30), dtype=torch.float32, device=device)
        self.n = n

    def lookup(self, cos, which):
        """which: 0 R_te, 1 R_tm, 2 T_te, 3 T_tm, 4 mean of R_te and R_tm. Linear interpolation in cos."""
        x = cos.clamp(0, 1) * (self.n - 1)
        i0 = x.floor().long().clamp(max=self.n - 2)
        w = x - i0
        t = self.tab[which]
        return t[i0] * (1 - w) + t[i0 + 1] * w

    def power(self, cos, f_te, kind):
        """Power fraction for a V-polarized wave split f_te / (1 - f_te) into TE / TM. kind 'R' or 'T'."""
        a, b = (0, 1) if kind == "R" else (2, 3)
        return f_te * self.lookup(cos, a) + (1 - f_te) * self.lookup(cos, b)


def te_share(k, n):
    """Share of a vertically polarized (theta-hat) field that is TE for propagation k on a surface
    with normal n. k, n: (..., 3) unit vectors in (row, col, z)."""
    rho = k[..., :2].norm(dim=-1).clamp_min(1e-6)
    theta_hat = torch.stack([k[..., 0] * k[..., 2] / rho, k[..., 1] * k[..., 2] / rho, -rho], -1)
    e = torch.linalg.cross(k, n, dim=-1)
    en = e.norm(dim=-1)
    f = ((theta_hat * e).sum(-1) / en.clamp_min(1e-6)) ** 2
    return torch.where(en > 1e-6, f, torch.full_like(f, 0.5)).clamp(0, 1)


def normals(hm_t):
    """Unit surface normals (H, W, 3) in (row, col, z) and the surface area of each 1 m^2 pixel."""
    gr = torch.zeros_like(hm_t); gc = torch.zeros_like(hm_t)
    gr[1:-1] = (hm_t[2:] - hm_t[:-2]) / 2; gr[0] = hm_t[1] - hm_t[0]; gr[-1] = hm_t[-1] - hm_t[-2]
    gc[:, 1:-1] = (hm_t[:, 2:] - hm_t[:, :-2]) / 2; gc[:, 0] = hm_t[:, 1] - hm_t[:, 0]; gc[:, -1] = hm_t[:, -1] - hm_t[:, -2]
    n = torch.stack([-gr, -gc, torch.ones_like(gr)], -1)
    area = n.norm(dim=-1)
    return n / area[..., None], area, gr, gc


@torch.no_grad()
def crossing_loss(hm_t, grads, tx, tables, samples_per_m=1.0, chunk=32, max_cross=8, rx_shift=(0.0, 0.0),
                  target_h=RX_HEIGHT_M, count_h=None):
    """Straight TX -> RX line for every pixel: number of terrain crossings and, per band, the total
    slab transmission loss in dB over those crossings (the first max_cross of them; more than that
    is already hundreds of dB). rx_shift moves every receiver by (rows, cols) within its pixel.
    target_h is the line's end height above the ground (1 m receivers; near 0 for ground points).
    count_h: if given, the crossing count is for a line ending count_h above the ground instead
    (same terrain samples, so nearly free). With no tables, only the count is computed."""
    dev = hm_t.device
    H, W = hm_t.shape
    r0, c0, z0 = tx
    ra = torch.arange(H, device=dev, dtype=torch.float32)
    ca = torch.arange(W, device=dev, dtype=torch.float32)
    horiz = torch.hypot(ra[:, None] - r0, ca[None, :] - c0)
    K = max(int(np.ceil(float(horiz.max()) * samples_per_m)), 2)
    # pad every line to one length (more points at the receiver end, all marked as above ground),
    # so the compiled kernel sees the same shapes on every map
    Kp = max(K, int(np.ceil(np.hypot(H, W) * samples_per_m)))
    t = torch.cat([torch.zeros(1, device=dev), torch.arange(1, K, device=dev, dtype=torch.float32) / K,
                   torch.ones(Kp - K + 1, device=dev)])
    end = torch.arange(Kp + 1, device=dev) >= K
    grads2 = torch.stack(grads)
    txt = torch.tensor([r0, c0, z0], device=dev, dtype=torch.float32)
    bands = list(tables)
    ttab = torch.stack([tables[b].tab[2:4] for b in bands]) if bands else torch.zeros(0, 2, 2, device=dev)
    n_cross, loss = [], []
    for s in range(0, H, chunk):
        R = ra[s:s + chunk, None].expand(-1, W) + rx_shift[0]
        Cc = ca[None, :].expand(R.shape[0], -1) + rx_shift[1]
        ground = hm_t[s:s + chunk] if rx_shift == (0.0, 0.0) else _bilinear(hm_t, R, Cc)
        nc, ls = _crossing_chunk(hm_t, grads2, R, Cc, ground, t, end, txt, ttab, float(target_h),
                                 -1.0 if count_h is None else float(count_h), int(max_cross))
        n_cross.append(nc)
        loss.append(ls)
    loss = torch.cat(loss, 1)
    return torch.cat(n_cross), {b: loss[i] for i, b in enumerate(bands)}


@_fast
def _crossing_chunk(hm_t, grads2, R, Cc, ground, t, end, tx, ttab, target_h: float, count_h: float, max_cross: int):
    """crossing_loss for a block of rows. end marks the receiver end and its padding (set above ground).
    count_h < 0 means count on the target_h line.
    ttab (B, 2, n): |T|^2 for TE and TM per band. Returns n_cross (rows, W), loss (B, rows, W)."""
    H, W = hm_t.shape
    r0, c0, z0 = tx[0], tx[1], tx[2]
    sy, sx = 2.0 / (H - 1), 2.0 / (W - 1)
    a = torch.stack([c0 * sx - 1, r0 * sy - 1])
    b = torch.stack([(Cc - c0) * sx, (R - r0) * sy], -1)
    ter = _sample(hm_t, torch.addcmul(a, b[..., None, :], t[:, None]))

    def under_line(h):
        under = ter - (z0 + (ground[..., None] + h - z0) * t)
        under[..., 0] = -1.0                        # both antennas are above the ground
        return under.masked_fill(end, -1.0)

    def crossings(under):
        above = under > 0
        return above[..., :-1] != above[..., 1:]

    under = under_line(target_h)
    cross = crossings(under)
    count_cross = cross if count_h < 0 else crossings(under_line(count_h))
    n_cross = count_cross.sum(-1).float()
    B = ttab.shape[0]
    if B == 0:
        return n_cross, torch.zeros(0, *n_cross.shape, device=n_cross.device)
    # only the first few crossings per line need the (costly) angle work:
    # the j-th crossing is where the running count of crossings first reaches j
    u0, u1 = under[..., :-1], under[..., 1:]
    L = cross.shape[-1]
    m = min(max_cross, L)
    count = cross.to(torch.int32).cumsum(-1)
    j = torch.arange(1, m + 1, device=count.device, dtype=torch.int32).expand(*count.shape[:-1], m).contiguous()
    idx = torch.searchsorted(count, j).clamp(max=L - 1).long()
    real = j <= count[..., -1:]
    g0, g1 = u0.gather(-1, idx), u1.gather(-1, idx)
    t0, t1 = t[:-1][idx], t[1:][idx]
    tc = t0 + (t1 - t0) * (g0 / (g0 - g1 + 1e-12)).clamp(0, 1)
    gr, gc = _sample(grads2, torch.addcmul(a, b[..., None, :], tc[..., None]))
    n = torch.stack([-gr, -gc, torch.ones_like(gr)], -1)
    n = n / n.norm(dim=-1, keepdim=True)
    k = torch.stack([R - r0, Cc - c0, ground + target_h - z0], -1)
    k = (k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6))[..., None, :].expand_as(n)
    cos_i = (n * k).sum(-1).abs()
    f_te = te_share(k, n)
    nt = ttab.shape[-1]
    x = cos_i.clamp(0, 1) * (nt - 1)
    i0 = x.floor().long().clamp(max=nt - 2)
    w = x - i0
    out = []
    for bi in range(B):
        te = ttab[bi, 0][i0] * (1 - w) + ttab[bi, 0][i0 + 1] * w
        tm = ttab[bi, 1][i0] * (1 - w) + ttab[bi, 1][i0 + 1] * w
        lin = f_te * te + (1 - f_te) * tm
        out.append(torch.where(real, -10 * torch.log10(lin), torch.zeros_like(lin)).sum(-1))
    return n_cross, torch.stack(out)


@torch.no_grad()
def polar_visibility(hm_t, src, target_h, n_ang=1024, d_rho=1.0):
    """Viewsheds from several sources at once. src: (S, 3) (row, col, z). Returns (S, H, W) in [0, 1]:
    whether a point target_h above the ground at each pixel sees the source. Terrain outside the
    tile does not block (the simulated mesh ends at the tile edge).

    Works on a polar grid around each source: elevation of the terrain seen from the source, a
    running maximum along each ray (the horizon), then a target is visible if it is above the
    horizon of everything closer. Sampled back to pixels bilinearly."""
    return _viewshed(hm_t, src, float(target_h), int(n_ang), float(d_rho))


@_fast
def _viewshed(hm_t, src, target_h: float, n_ang: int, d_rho: float):
    dev = hm_t.device
    H, W = hm_t.shape
    S = src.shape[0]
    R = math.ceil(math.hypot(H, W) / d_rho) + 1                  # math, not numpy: no graph break
    ang = torch.arange(n_ang, device=dev, dtype=torch.float32) * (2 * np.pi / n_ang)
    rho = torch.arange(1, R + 1, device=dev, dtype=torch.float32) * d_rho
    sy, sx = 2.0 / (H - 1), 2.0 / (W - 1)
    step = torch.stack([torch.sin(ang)[:, None] * rho * sx, torch.cos(ang)[:, None] * rho * sy], -1)   # (n_ang, R, 2)
    g = step[None] + torch.stack([src[:, 1] * sx - 1, src[:, 0] * sy - 1], -1)[:, None, None, :]
    inside = g.abs().amax(-1) <= 1
    ter = _sample(hm_t, g)
    z = src[:, 2, None, None]
    horizon = torch.cummax(((ter - z) / rho).masked_fill_(~inside, -1e9), dim=-1).values
    # visible if above the horizon of everything closer; the angle wraps (row n_ang = row 0)
    vis = torch.empty(S, n_ang + 1, R, device=dev)
    vis[:, :n_ang, 0] = 1.0
    vis[:, :n_ang, 1:] = ((ter[..., 1:] + target_h - z) / rho[1:] >= horizon[..., :-1]).float()
    vis[:, n_ang] = vis[:, 0]
    # back to pixels
    ra = torch.arange(H, device=dev, dtype=torch.float32)
    ca = torch.arange(W, device=dev, dtype=torch.float32)
    dr = ra[None, :, None] - src[:, 0, None, None]
    dc = ca[None, None, :] - src[:, 1, None, None]
    a = torch.remainder(torch.atan2(dc, dr), 2 * np.pi) / (2 * np.pi) * n_ang
    dist = torch.sqrt(dr * dr + dc * dc)                          # (hypot has no compiled MPS kernel)
    p = dist / d_rho - 1                                          # index of rho
    # bilinear in (angle, rho) on the (n_ang + 1, R) polar image, rho clamped at its ends
    a, p = torch.broadcast_tensors(a, p)
    g = torch.stack([p * (2.0 / (R - 1)) - 1, a * (2.0 / n_ang) - 1], -1)
    out = torch.nn.functional.grid_sample(vis[:, None], g, mode="bilinear", padding_mode="border",
                                          align_corners=True)[:, 0]
    # the source's own neighborhood (closer than one step) is always visible
    near = dist < d_rho
    return torch.where(near, torch.ones_like(out), out)


def _patch_geometry(rx_r, rx_c, rx_z, sc, soften2: float, src_h: float):
    """Unit vectors patch -> RX (S, H, W) x 3 and the spreading factor 1 / (pi (d^2 + soften^2))."""
    dr = rx_r[None] - sc[:, 0, None, None]
    dc = rx_c[None] - sc[:, 1, None, None]
    dz = rx_z[None] - (sc[:, 2] - src_h)[:, None, None]
    d2sq = dr * dr + dc * dc + dz * dz
    inv = 1.0 / d2sq.sqrt().clamp_min(1e-3)
    return dr * inv, dc * inv, dz * inv, 1.0 / (np.pi * (d2sq + soften2))


def _toward(ur, uc, uz, w):
    """u . w per source: u components (S, H, W), w (S, 3)."""
    return ur * w[:, 0, None, None] + uc * w[:, 1, None, None] + uz * w[:, 2, None, None]


@_fast
def _scatter_chunk(rx_r, rx_c, rx_z, nr, nc, nz, sc, w, vis, rtab, soften2: float, src_h: float):
    """First bounce from one chunk of patches. w (B, S, 3): weighted patch normals per band;
    rtab (B, n): mean |R|^2 over cos. Returns (3, B, H, W): seen, hidden (thru), and the
    irradiance x cos x |R|^2 that the second bounce re-radiates."""
    ur, uc, uz, spread = _patch_geometry(rx_r, rx_c, rx_z, sc, soften2, src_h)
    cos_q = (-(ur * nr + uc * nc + uz * nz)).clamp_min(0)       # ground at the target faces the patch
    n = rtab.shape[-1]
    x = cos_q.clamp(0, 1) * (n - 1)
    i0 = x.floor().long().clamp(max=n - 2)
    fw = x - i0
    out = []
    for b in range(w.shape[0]):
        e = _toward(ur, uc, uz, w[b]).clamp_min(0) * spread
        ve = vis * e
        r_avg = rtab[b][i0] * (1 - fw) + rtab[b][i0 + 1] * fw
        out.append(torch.stack([ve.sum(0), ((1 - vis) * e).sum(0), (ve * cos_q * r_avg).sum(0)]))
    return torch.stack(out, 1)


@_fast
def _scat2_chunk(rx_r, rx_c, rx_z, sc, n2, vis, soften2: float, src_h: float):
    """Second bounce from one chunk of patches. n2 (B, S, 3). Returns (B, H, W)."""
    ur, uc, uz, spread = _patch_geometry(rx_r, rx_c, rx_z, sc, soften2, src_h)
    return torch.stack([(vis * _toward(ur, uc, uz, n2[b]).clamp_min(0) * spread).sum(0) for b in range(n2.shape[0])])


@torch.no_grad()
def scatter_power(hm_t, geo, tx, tables, block=16, src_h=0.5, soften=None, ground_h=0.1, src_chunk=64, tau=None):
    """Lambertian scattering, per band, in 1/m^2 (same scale as 1/d^2). Returns three maps per band:

      scat    single bounce: TX -> lit ground -> RX, the RX sees the patch
      scat2   second bounce: TX -> lit ground -> any ground -> RX (fills deep shadow)
      thru    single bounce where the patch is hidden from the RX by terrain. At 415 MHz such
              paths still pass through the hill (slab transmission); the fit scales this map.

    Each lit ground pixel p collects  A_p cos(theta_i) / d1^2  of the TX power, reflects |R|^2 of it,
    and S^2 of that scatters with pattern cos(theta_o)/pi. Pixels are grouped into block x block
    patches; a patch keeps its total weight and its weighted normal vector, so the cos(theta_o)
    factor stays exact up to the patch position. Visibility patch -> RX uses one viewshed per patch.
    Every patch is a source for the second bounce, lit or not.

    tau (optional, per band, (H, W)): power fraction reaching each ground point through the slab
    crossings on the TX -> ground line. Ground behind a hill then still scatters, dimmed by tau.
    Without it, ground is lit (1) or not (0). Patch positions always use the lit-only weights so
    the viewsheds are shared by both bands.
    """
    n, area = geo["n"], geo["area"]
    dev = hm_t.device
    H, W = hm_t.shape
    r0, c0, z0 = tx
    ra = torch.arange(H, device=dev, dtype=torch.float32)
    ca = torch.arange(W, device=dev, dtype=torch.float32)
    P = torch.stack([ra[:, None].expand(H, W), ca[None, :].expand(H, W), hm_t], -1)   # ground points
    to_tx = torch.tensor([r0, c0, z0], device=dev) - P
    d1 = to_tx.norm(dim=-1).clamp_min(0.5)
    u_in = to_tx / d1[..., None]                                  # ground -> TX
    facing = (n * u_in).sum(-1)
    lit = polar_visibility(hm_t, torch.tensor([[r0, c0, z0]], device=dev), ground_h)[0] * (facing > 0)
    cos_i = facing.clamp(0, 1)
    geo_w = lit * area * cos_i / d1 ** 2                           # band-independent part
    f_te = te_share(-u_in, n)
    s2 = SCATTERING ** 2

    def pool(x):
        return torch.nn.functional.avg_pool2d(x[None, None], block, block)[0, 0] * block * block

    # every patch is a source: lit patches sit at their lit-weighted centroid, dark ones at their center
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
        w1[b] = torch.stack([pool(w * n[..., j]).flatten() for j in range(3)], -1)   # (n_src, 3) weighted normals
    soften2 = (block / 2) ** 2 if soften is None else soften ** 2
    bands = list(tables)
    rtab = torch.stack([tables[b].tab[4] for b in bands])        # mean |R|^2 of TE and TM, per band
    rx = (ra[:, None].expand(H, W), ca[None, :].expand(H, W), hm_t + RX_HEIGHT_M, n[..., 0], n[..., 1], n[..., 2])
    w1s = torch.stack([w1[b] for b in bands])
    acc = torch.zeros(3, len(bands), H, W, device=dev)            # scat, thru, second-bounce irradiance
    vis_all = []
    for s in range(0, n_src, src_chunk):
        sc = src[s:s + src_chunk]
        vis = polar_visibility(hm_t, sc, RX_HEIGHT_M + src_h)        # target 1 m up, seen from src_h up
        vis_all.append(vis)
        acc += _scatter_chunk(*rx, sc, w1s[:, s:s + src_chunk], vis, rtab, float(soften2), float(src_h))
    n2 = []
    for i in range(len(bands)):
        w2 = acc[2, i] * area * s2
        n2.append(torch.stack([pool(w2 * n[..., j]).flatten() for j in range(3)], -1))
    n2 = torch.stack(n2)
    scat2 = torch.zeros(len(bands), H, W, device=dev)
    for k, s in enumerate(range(0, n_src, src_chunk)):
        scat2 += _scat2_chunk(*rx[:3], src[s:s + src_chunk], n2[:, s:s + src_chunk], vis_all[k], float(soften2), float(src_h))
    return {b: {"scat": acc[0, i], "thru": acc[1, i], "scat2": scat2[i]} for i, b in enumerate(bands)}


@torch.no_grad()
def ground_reflection_power(geo, tx_agl, horiz, n_cross, tables):
    """Flat-ground two-ray specular reflection for line-of-sight pixels, in 1/m^2.
    Grazing angle from the antenna heights above their local ground; V-pol on flat ground is TM."""
    h = tx_agl + RX_HEIGHT_M
    dr2 = horiz ** 2 + h ** 2
    cos_i = h / dr2.sqrt()                       # cos of incidence from the normal = sin(grazing)
    out = {}
    for b, tab in tables.items():
        r2 = tab.lookup(cos_i, 1)                # TM
        out[b] = torch.where(n_cross == 0, (1 - SCATTERING ** 2) * r2 / dr2, torch.zeros_like(dr2))
    return out


def gaussian_blur(p, sigma):
    """Separable Gaussian blur of an (H, W) map, edges padded by replication. sigma in pixels; <= 0 is a no-op."""
    if not sigma or sigma <= 0:
        return p
    r = int(np.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, device=p.device, dtype=p.dtype)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    q = torch.nn.functional.pad(p[None, None], (r, r, r, r), mode="replicate")
    q = torch.nn.functional.conv2d(q, k.view(1, 1, 1, -1))
    q = torch.nn.functional.conv2d(q, k.view(1, 1, -1, 1))
    return q[0, 0]


def tx_position(tx, shape, frame="pixel", offset=(0.0, 0.0)):
    """Where the transmitter sits in pixel coordinates.

    frame "pixel": at its (row, col) index. frame "scale256": the organizers' grid spans 256/255 m
    per pixel while the TX was placed at its index in meters, measured from the bottom-left corner
    (the origin after their flipud). In pixels that is 255/256 of the index from that corner.
    Found on train maps: it beats any constant shift (scripts in the research notes, Dec 10 2026).
    offset is added on top."""
    H, W = shape
    r, c = float(tx[0]), float(tx[1])
    if frame == "scale256":
        r, c = r + (H - 1 - r) / H, c - c / W
    elif frame != "pixel":
        raise ValueError(f"unknown tx frame {frame!r}")
    return r + offset[0], c + offset[1]


@torch.no_grad()
def mechanisms(hm, tx, tx_z, tx_agl, device="cpu", offset=(0.0, 0.0), tx_frame="pixel", block=16, src_h=0.5,
               subpixel=1, tx_thru=False, blur=None, bands=("415", "58"), tables=None):
    """All mechanism power maps for one map. Returns numpy float32 arrays:
    d3, n_cross, lit_frac, lit_sub, and per band slab_db, p_dir, p_scat, p_scat2, p_thru, p_spec.
    n_cross counts crossings of the line to the pixel-center receiver. lit_frac is the share of the
    pixel's receivers (subpixel x subpixel) whose line to the TX crosses no terrain. With
    subpixel > 1, slab_db is the loss of the mean transmitted power over those receivers.

    subpixel > 1 averages the direct path in linear power over a subpixel x subpixel grid of
    receivers inside each pixel, like the simulator's per-cell average (soft shadow edges).
    blur (sigma in pixels, a float or {band: sigma}) then blurs the direct-path power map with a
    Gaussian. The truth's shadow edges are softer than one pixel: on 30 train maps one pass plus
    sigma 0.4-0.6 beat any receiver grid inside the pixel (research notes, Dec 10 2026).
    tx_thru lights the ground for scattering through hills too (slab transmission), not only in
    line of sight."""
    hm_t = torch.as_tensor(np.array(hm, dtype=np.float32), device=device)
    H, W = hm_t.shape
    if tables is None:
        tables = {b: SlabTable(b, device) for b in bands}
    n, area, gr, gc = normals(hm_t)
    geo = {"n": n, "area": area}
    txp = (*tx_position(tx, (H, W), tx_frame, offset), float(tx_z))
    ra = torch.arange(H, device=device, dtype=torch.float32)
    ca = torch.arange(W, device=device, dtype=torch.float32)
    horiz = torch.hypot(ra[:, None] - txp[0], ca[None, :] - txp[1])
    d3 = torch.sqrt(horiz ** 2 + (txp[2] - hm_t - RX_HEIGHT_M) ** 2).clamp_min(0.5)
    n_cross = None
    if subpixel == 1:
        n_cross, slab_db = crossing_loss(hm_t, (gr, gc), txp, tables)
        p_dir = {b: 10 ** (-slab_db[b] / 10) / d3 ** 2 for b in tables}
    else:
        offs = (torch.arange(subpixel, dtype=torch.float32) + 0.5) / subpixel - 0.5
        acc = {b: torch.zeros_like(d3) for b in tables}
        trans = {b: torch.zeros_like(d3) for b in tables}
        lit = torch.zeros_like(d3)
        lit_sub = []
        for dr_ in offs.tolist():
            for dc_ in offs.tolist():
                nc_sub, sd = crossing_loss(hm_t, (gr, gc), txp, tables, rx_shift=(dr_, dc_))
                lit += (nc_sub == 0).float()
                lit_sub.append((nc_sub == 0).float())
                rz = _bilinear(hm_t, ra[:, None].expand(H, W) + dr_, ca[None, :].expand(H, W) + dc_) + RX_HEIGHT_M
                dd = ((ra[:, None] + dr_ - txp[0]) ** 2 + (ca[None, :] + dc_ - txp[1]) ** 2 + (txp[2] - rz) ** 2)
                for b in tables:
                    acc[b] += 10 ** (-sd[b] / 10) / dd.clamp_min(0.25)
                    trans[b] += 10 ** (-sd[b] / 10)
        p_dir = {b: acc[b] / subpixel ** 2 for b in tables}
        slab_db = {b: -10 * torch.log10((trans[b] / subpixel ** 2).clamp_min(1e-30)) for b in tables}
        lit_frac = lit / subpixel ** 2
    if blur:
        sig = blur if isinstance(blur, dict) else {b: blur for b in tables}
        p_dir = {b: gaussian_blur(p_dir[b], sig.get(b, 0.0)) for b in tables}
    tau = None
    if tx_thru:
        # ground points share their terrain samples with the pixel-center receivers above them,
        # so the same pass also counts crossings for the 1 m line when that is still missing
        nc, g_db = crossing_loss(hm_t, (gr, gc), txp, tables, target_h=0.1,
                                 count_h=RX_HEIGHT_M if n_cross is None else None)
        n_cross = nc if n_cross is None else n_cross
        tau = {b: 10 ** (-g_db[b] / 10) for b in tables}
    if n_cross is None:
        n_cross, _ = crossing_loss(hm_t, (gr, gc), txp, {})
    if subpixel == 1:
        lit_frac = (n_cross == 0).float()
        lit_sub = [lit_frac]
    scat = scatter_power(hm_t, geo, txp, tables, block=block, src_h=src_h, tau=tau)
    p_spec = ground_reflection_power(geo, float(tx_agl), horiz, n_cross, tables)
    out = {"d3": d3, "n_cross": n_cross, "lit_frac": lit_frac}
    for b in tables:
        out[b] = {"slab_db": slab_db[b], "p_dir": p_dir[b],
                  "p_scat": scat[b]["scat"], "p_scat2": scat[b]["scat2"], "p_thru": scat[b]["thru"],
                  "p_spec": p_spec[b]}
    to_np = lambda x: x.float().cpu().numpy()
    return {"d3": to_np(out["d3"]), "n_cross": to_np(out["n_cross"]), "lit_frac": to_np(out["lit_frac"]),
            "lit_sub": to_np(torch.stack(lit_sub)),
            **{b: {k: to_np(v) for k, v in out[b].items()} for b in tables}}


def pure_physics_db(mech, band):
    """Pathloss in dB from the mechanism powers with nothing fitted (no through-hill scattering)."""
    m = mech[band]
    p = m["p_dir"] + m["p_scat"] + m["p_scat2"] + m["p_spec"]
    return pl_offset_db(band) - 10 * np.log10(np.maximum(p, 1e-30))
