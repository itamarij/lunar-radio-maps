"""Line of sight against the terrain as the simulator may have meshed it.

The ray tracer intersects rays with a triangle mesh built from the heightmap, one vertex per
pixel and two triangles per grid square. lunar.physics and lunar.raytrace instead interpolate the
terrain bilinearly, which is a different surface: within a square it bulges or sags relative to
either triangulation, by up to a quarter of the height difference across the square's diagonals.

    height_at(hm, r, c, surface)    terrain height on one of SURFACES
    rx_position(r, c, H, W, frame)  where a radio-map cell's centre sits in pixel coordinates
    blocked(hm, tx, rx, surface)    does the straight segment TX -> RX pass under the terrain

On a triangulated surface the height along a straight line is piecewise linear, with breaks only
where the line crosses a grid row, a grid column or the triangles' diagonal. The terrain-minus-line
difference is then largest at one of those crossings, so blocked() checks exactly those points
and is exact. On the bilinear surface it adds a dense set of samples along the line.
"""

import torch

SURFACES = ("bilinear", "tri_main", "tri_anti")
# tri_main: each square split along (r, c) - (r+1, c+1); tri_anti: along (r, c+1) - (r+1, c).
RX_FRAMES = ("index", "scale256", "cell256")


def height_at(hm, r, c, surface="bilinear"):
    """hm (H, W); r, c float tensors of one shape (pixel coordinates, clamped to the map)."""
    H, W = hm.shape
    r = r.clamp(0, H - 1)
    c = c.clamp(0, W - 1)
    r0 = r.floor().clamp(max=H - 2)
    c0 = c.floor().clamp(max=W - 2)
    fr, fc = r - r0, c - c0
    i = (r0 * W + c0).long()
    flat = hm.reshape(-1)
    h00, h01, h10, h11 = flat[i], flat[i + 1], flat[i + W], flat[i + W + 1]
    if surface == "bilinear":
        return (h00 * (1 - fc) + h01 * fc) * (1 - fr) + (h10 * (1 - fc) + h11 * fc) * fr
    if surface == "tri_main":
        upper = h00 + fc * (h01 - h00) + fr * (h11 - h01)          # triangle (0,0) (0,1) (1,1)
        lower = h00 + fr * (h10 - h00) + fc * (h11 - h10)          # triangle (0,0) (1,0) (1,1)
        return torch.where(fc >= fr, upper, lower)
    if surface == "tri_anti":
        near = h00 + fc * (h01 - h00) + fr * (h10 - h00)           # triangle (0,0) (0,1) (1,0)
        far = h11 + (1 - fc) * (h10 - h11) + (1 - fr) * (h01 - h11)  # triangle (1,1) (1,0) (0,1)
        return torch.where(fr + fc <= 1, near, far)
    raise ValueError(f"unknown surface {surface!r}")


def rx_position(r, c, H, W, frame="index"):
    """Pixel coordinates of the receiver for cell (r, c) (rows counted from the top).

    index     at the heightmap sample (r, c): what lunar.physics and lunar.raytrace assume
    scale256  like the TX (lunar.raytrace.tx_position): cell index in metres from the bottom-left
              corner on a mesh whose vertices are 256/255 m apart, i.e. 255/256 of the index
    cell256   the centre of 1 m cells tiling that 256 m mesh: (index + 0.5) * 255/256 from the
              bottom-left corner
    Returns (r, c) and the cell's width in pixels."""
    if frame == "index":
        return r, c, 1.0
    s = (H - 1) / H
    if frame == "scale256":
        return (H - 1) - (H - 1 - r) * s, c * (W - 1) / W, s
    if frame == "cell256":
        return (H - 1) - (H - 1 - r + 0.5) * s, (c + 0.5) * (W - 1) / W, s
    raise ValueError(f"unknown rx frame {frame!r}")


def _crossings(a0, da, ks):
    """t at which a0 + da * t equals each of ks: (n, len(ks)); -1 where the line is parallel."""
    ok = da.abs() > 1e-9
    t = (ks[None, :] - a0) / torch.where(ok, da, torch.ones_like(da))
    return torch.where(ok, t, torch.full_like(t, -1.0))


def _candidates(tx, d, H, W, surface, dense):
    dev = d.device
    dr, dc = d[:, 0:1], d[:, 1:2]
    ts = [_crossings(tx[0], dr, torch.arange(H, device=dev, dtype=torch.float32)),
          _crossings(tx[1], dc, torch.arange(W, device=dev, dtype=torch.float32))]
    if surface == "tri_main":                                       # diagonals r - c = k
        ts.append(_crossings(tx[0] - tx[1], dr - dc, torch.arange(-(W - 1), H, device=dev, dtype=torch.float32)))
    elif surface == "tri_anti":                                     # diagonals r + c = k
        ts.append(_crossings(tx[0] + tx[1], dr + dc, torch.arange(0, H + W - 1, device=dev, dtype=torch.float32)))
    else:
        ts.append((torch.arange(1, dense, device=dev, dtype=torch.float32) / dense).expand(d.shape[0], -1))
    return torch.cat(ts, 1)


@torch.no_grad()
def blocked(hm, tx, rx, surface="bilinear", chunk=8192, dense=1024, eps=1e-6):
    """hm (H, W); tx (3,) and rx (N, 3) as (row, col, z) in pixel coordinates and metres.
    Returns (N,) bool: True where the open segment TX -> RX goes below the terrain surface."""
    H, W = hm.shape
    out = []
    for s in range(0, rx.shape[0], chunk):
        d = rx[s:s + chunk] - tx
        t = _candidates(tx, d, H, W, surface, dense)
        inside = (t > eps) & (t < 1 - eps)
        t = t.clamp(0, 1)
        h = height_at(hm, tx[0] + d[:, 0:1] * t, tx[1] + d[:, 1:2] * t, surface)
        out.append(((h > tx[2] + d[:, 2:3] * t) & inside).any(1))
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.bool, device=hm.device)
