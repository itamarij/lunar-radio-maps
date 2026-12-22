"""Helmholtz-equation quantities of a pathloss map (RadioDiff-k2, Wang et al. 2025, arXiv 2504.15623).

A field u obeying the Helmholtz equation lap(u) + k^2 u = 0 has, per pixel, an effective
wavenumber k_eff^2 = -lap(A) / A with A the field amplitude (their Eq. 33). Where k_eff^2 < 0 the
amplitude curves upward (shadow boundaries, scattering points, sources): the paper's "map outline",
which a first model predicts and a second model uses as guidance.

    outline_target      the outline mask 1{k_eff^2 < 0} from a pathloss map in dB
    smooth_laplacian    lap of the lightly smoothed map; on the dB map this is -lap(log A) up to a
                        constant, their log variant (Eq. 32), which is 0 for free-space loss in 2D
                        (log r is harmonic), so it shows where the map departs from free space
    core_mask           valid pixels far enough from invalid ones (and the map edge) that the
                        smoothed derivatives there use valid pixels only

The paper smooths "mildly" before differentiating without giving a width; sigma is 1 px here.
"""

import math

import torch
import torch.nn.functional as F


def gaussian_blur(x, sigma):
    """Separable Gaussian blur of (B, C, H, W), reflect padding."""
    if sigma <= 0:
        return x
    r = max(1, math.ceil(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)


def laplacian5(x):
    """5-point Laplacian (grid spacing 1 px), replicate padding."""
    p = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return p[..., :-2, 1:-1] + p[..., 2:, 1:-1] + p[..., 1:-1, :-2] + p[..., 1:-1, 2:] - 4 * x


def support_radius(sigma):
    return (max(1, math.ceil(3 * sigma)) if sigma > 0 else 0) + 1


def core_mask(mask, sigma):
    """mask (B, C, H, W) bool -> valid pixels whose blur + Laplacian stencil lies on valid pixels."""
    r = support_radius(sigma)
    bad = F.pad((~mask).float(), (r, r, r, r), value=1.0)                       # outside the map = invalid
    return F.max_pool2d(bad, 2 * r + 1, stride=1) == 0


def smooth_laplacian(pl_db, sigma=1.0):
    return laplacian5(gaussian_blur(pl_db.float(), sigma))


def outline_target(pl_db, sigma=1.0, ref_db=100.0):
    """1.0 where k_eff^2 = -lap(A) / A < 0, i.e. lap(A) > 0, with A = 10^(-(PL - ref) / 20) the
    linear amplitude (ref only keeps the numbers in float32 range; the sign does not depend on it)."""
    amp = torch.pow(10.0, -(pl_db.float() - ref_db) / 20.0)
    return (laplacian5(gaussian_blur(amp, sigma)) > 0).float()
