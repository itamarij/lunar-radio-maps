"""Model input channels from the ray-tracing mechanisms in lunar.raytrace.

raytrace.mechanisms() gives, per band, the power of each propagation mechanism
(direct path with slab transmission through terrain, single and double diffuse
scattering, scattering through terrain, flat-ground reflection) and the total
slab loss on the direct line. Here each power becomes a pathloss in dB
(20 log10(4 pi / lambda) - 10 log10(power)), and the fitted physics formula
(lunar.physics_formula, gains only) adds one complete pathloss map per band.

mechanisms() works on one map at a time; raytrace_features() loops over the
batch. For training, scripts/cache_features.py --kind raytrace stores the
output once.
"""

import json

import numpy as np
import torch

from .data import REPO_ROOT
from .physics_formula import GAINS, powers
from .raytrace import SlabTable, mechanisms, pl_offset_db

RT_BANDS = ("415", "58")
_PER_BAND = ("pl_dir", "pl_scat", "pl_scat2", "pl_thru", "pl_spec", "slab_db")
RT_KEYS = tuple(f"{k}_{b}" for b in RT_BANDS for k in _PER_BAND) + ("n_cross", "phys_415", "phys_58")
PL_CAP = 300.0          # dB; a mechanism with no power at a pixel reads as this
# Named settings. "blur": the best physics config in results/raytrace_blur_val.json (2x2 receivers
# per pixel, direct-path blur 0.5 / 0.4 px, 3.10 dB on val with the LOS terms). "v1": the first
# cached config (1 receiver, blur 0.5 both bands, gains fitted with 3x3 receivers and no blur).
RT_PRESETS = {
    "blur": dict(subpixel=2, blur={"415": 0.5, "58": 0.4}, fit="raytrace_blur_physics_fit_weights.json"),
    "v1": dict(subpixel=1, blur=0.5, fit="raytrace_physics_fit_weights.json"),
}


def default_rt_cfg(preset="blur"):
    """Settings for mechanisms() plus the fitted gains (copied in, so a checkpoint or cache is
    self-contained). blur is one sigma in pixels or {band: sigma}."""
    p = RT_PRESETS[preset]
    fit = json.loads((REPO_ROOT / "results" / p["fit"]).read_text())
    assert fit["gains"] == list(GAINS)
    return dict(tx_frame="scale256", block=16, src_h=0.5, subpixel=p["subpixel"], tx_thru=True, blur=p["blur"],
                log_gains={b: [float(v) for v in fit["log_gains"][b]] for b in RT_BANDS})


def rt_cfg_from(preset="blur", subpixel=None, blur=None, block=None):
    """A preset with optional overrides. blur: None, a number, or "a,b" (415 MHz, 5.8 GHz)."""
    cfg = default_rt_cfg(preset)
    if subpixel is not None:
        cfg["subpixel"] = int(subpixel)
    if blur is not None:
        v = [float(x) for x in str(blur).split(",")]
        cfg["blur"] = v[0] if len(v) == 1 else dict(zip(RT_BANDS, v))
    if block is not None:
        cfg["block"] = int(block)
    return cfg


_TABLES = {}


def _tables(device):
    key = str(device)
    if key not in _TABLES:
        _TABLES[key] = {b: SlabTable(b, device) for b in RT_BANDS}
    return _TABLES[key]


def _to_db(p, band):
    return np.minimum(pl_offset_db(band) - 10 * np.log10(np.maximum(p, 1e-30)), PL_CAP)


def map_features(hm, tx, tx_z, tx_agl, cfg, device, mech_fn=None, tables=None):
    """One map. hm (H, W) numpy; tx (row, col) pixel index. Returns (len(RT_KEYS), H, W) float32 numpy.
    mech_fn / tables: another implementation of lunar.raytrace.mechanisms and its slab tables
    (scripts/bench_raytrace.py times an older version this way)."""
    mech = (mech_fn or mechanisms)(hm, tx, tx_z, tx_agl, device=device, tx_frame=cfg["tx_frame"],
                                   block=cfg["block"], src_h=cfg["src_h"], subpixel=cfg["subpixel"],
                                   tx_thru=cfg["tx_thru"], blur=cfg["blur"] or None,
                                   tables=tables or _tables(device))
    out = []
    for b in RT_BANDS:
        m = mech[b]
        for k in ("p_dir", "p_scat", "p_scat2", "p_thru", "p_spec"):
            out.append(_to_db(m[k], b))
        out.append(np.minimum(m["slab_db"], PL_CAP))
    out.append(mech["n_cross"])
    for b in RT_BANDS:
        g = np.exp(np.asarray(cfg["log_gains"][b], dtype=np.float64))
        out.append(_to_db(powers(mech[b], mech["d3"]) @ g, b))
    return np.stack(out).astype(np.float32)


@torch.no_grad()
def raytrace_features(hm, tx_rc, tx_z, tx_agl, cfg=None):
    """Batched wrapper: hm (B, H, W), tx_rc (B, 2) pixel index, tx_z, tx_agl (B,). Returns
    (B, len(RT_KEYS), H, W) on hm's device."""
    cfg = cfg or default_rt_cfg()
    hm_np = hm.float().cpu().numpy()
    tx_np, z_np, a_np = tx_rc.float().cpu().numpy(), tx_z.float().cpu().numpy(), tx_agl.float().cpu().numpy()
    outs = [map_features(hm_np[i], (float(tx_np[i, 0]), float(tx_np[i, 1])), float(z_np[i]), float(a_np[i]),
                         cfg, hm.device) for i in range(len(hm_np))]
    return torch.from_numpy(np.stack(outs)).to(hm.device)
