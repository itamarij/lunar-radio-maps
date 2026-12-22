"""Compute the physics inputs once and store them for training.

    python scripts/precompute_physics.py --split train --maps 2000
    python scripts/precompute_physics.py --split val
    python scripts/precompute_physics.py --physics rt --split train --maps 2000   # ray-tracing physics
    python scripts/precompute_physics.py --physics rt --split val --maps 300

Writes data/physics/<split>/ (see lunar/training.py for the layout). For train
it also writes stats.json: per-channel mean and std, used to standardize the
inputs of every split, and the mean pathloss per band.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from lunar.data import BANDS, GRID, REPO_ROOT, Split, default_device, load_metadata
from lunar.formula import LosFormula
from lunar.training import CACHE_DIR, CHANNELS, RT_CACHE_DIR, RT_CHANNELS, physics_channels, rt_channels

RT_WEIGHTS = REPO_ROOT / "results" / "raytrace_blur_physics_fit_terms_weights.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=("train", "val"))
    ap.add_argument("--physics", default="los", choices=("los", "rt"),
                    help="los: the LOS formula (9 channels); rt: the ray-tracing physics (RT_CHANNELS)")
    ap.add_argument("--maps", type=int, default=0, help="random subset size; 0 = every map")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default=None, help="fitted weights (default: formula_weights.json for los, "
                                                     "the best ray-tracing fit for rt)")
    ap.add_argument("--device", default=default_device(), help="default: cuda, else mps, else cpu")
    ap.add_argument("--out", default=None, help="cache root (default data/physics or data/physics_rt)")
    args = ap.parse_args()
    rt_mode = args.physics == "rt"
    args.weights = args.weights or str(RT_WEIGHTS if rt_mode else REPO_ROOT / "results" / "formula_weights.json")
    args.out = args.out or str(RT_CACHE_DIR if rt_mode else CACHE_DIR)
    channels = RT_CHANNELS if rt_mode else CHANNELS

    load_metadata()                                           # refuses pre-correction metadata
    weights_bytes = Path(args.weights).read_bytes()
    if rt_mode:
        from lunar.physics_formula import PhysicsFormula
        from lunar.raytrace import SlabTable
        formula = PhysicsFormula.load(args.weights)
        tables = {b: SlabTable(b, args.device) for b in BANDS}
        make = lambda s: rt_channels(s, formula, tables, device=args.device)
    else:
        formula = LosFormula.load(args.weights)
        make = lambda s: physics_channels(s, formula, device=args.device)
    if "val" in str(formula.info.get("splits", "")):
        print("note: these formula weights were fit with val data; val scores would not be honest")

    split = Split(args.split)
    rows = np.arange(len(split))
    if args.maps:
        rows = np.sort(np.random.default_rng(args.seed).choice(len(split), args.maps, replace=False))
    n, out = len(rows), Path(args.out) / args.split
    out.mkdir(parents=True, exist_ok=True)

    mm = np.lib.format.open_memmap
    feat = mm(out / "feat.npy", "w+", np.float16, (n, len(channels), GRID, GRID))
    base = mm(out / "formula.npy", "w+", np.float32, (n, 2, GRID, GRID))
    pl = mm(out / "pl.npy", "w+", np.float32, (n, 2, GRID, GRID))
    mask = mm(out / "mask.npy", "w+", np.bool_, (n, 2, GRID, GRID))
    tx = np.zeros((n, 2), np.int16)

    t0 = time.time()
    for j, i in enumerate(rows):
        s = split.sample(int(i))
        f, b = make(s)
        if not np.isfinite(f).all() or not np.isfinite(b).all():
            raise ValueError(f"non-finite physics for sample {s['id']}")
        if np.abs(f).max() > 6e4:
            raise ValueError(f"sample {s['id']}: a channel overflows float16")
        feat[j], base[j] = f, b
        pl[j] = np.stack([s["pl"][bd] for bd in BANDS])
        mask[j] = np.stack([s["mask"][bd] for bd in BANDS])
        tx[j] = s["tx"]
        if (j + 1) % 200 == 0 or j + 1 == n:
            print(f"  {j + 1}/{n} maps  ({time.time() - t0:.0f}s)", flush=True)
    for a in (feat, base, pl, mask):
        a.flush()
    np.save(out / "tx.npy", tx)
    np.save(out / "index.npy", rows.astype(np.int64))
    info = {"split": args.split, "maps": n, "seed": args.seed if args.maps else None, "physics": args.physics,
            "channels": list(channels), "bands": list(BANDS),
            "formula_weights": str(Path(args.weights).resolve().relative_to(REPO_ROOT)),
            "formula_weights_sha256": hashlib.sha256(weights_bytes).hexdigest(),
            "formula_info": formula.info}
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n")

    if args.split == "train":
        # Channel stats from every 4th pixel of every map, accumulated in float64.
        s1 = np.zeros(len(channels)); s2 = np.zeros(len(channels)); cnt = 0
        pl_sum = np.zeros(2); pl_n = np.zeros(2); base_se = np.zeros(2)
        for j in range(n):
            x = np.asarray(feat[j, :, ::4, ::4], np.float64).reshape(len(channels), -1)
            s1 += x.sum(1); s2 += (x ** 2).sum(1); cnt += x.shape[1]
            for k in range(2):
                pl_sum[k] += pl[j, k][mask[j, k]].astype(np.float64).sum(); pl_n[k] += mask[j, k].sum()
                base_se[k] += ((base[j, k] - pl[j, k])[mask[j, k]].astype(np.float64) ** 2).sum()
        mean = s1 / cnt
        std = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-12))
        q = [i_ for i_, c in enumerate(channels) if c.startswith("lit_q")]
        if q:                                  # augment() swaps these, so they must share one scale
            mean[q], std[q] = mean[q].mean(), np.sqrt((std[q] ** 2).mean())
        stats = {"channels": list(channels), "channel_mean": mean.tolist(), "channel_std": std.tolist(),
                 "pl_mean_db": dict(zip(BANDS, (pl_sum / pl_n).tolist())),
                 "base_rmse_db": dict(zip(BANDS, np.sqrt(base_se / pl_n).tolist())),
                 "formula_weights_sha256": info["formula_weights_sha256"]}
        (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        print("channel   mean      std")
        for c, m_, s_ in zip(channels, mean, std):
            print(f"  {c:<18}{m_:>9.3f}{s_:>9.3f}")
    gb = sum(p.stat().st_size for p in out.glob("*.npy")) / 1e9
    print(f"saved {out} ({gb:.1f} GB)")


if __name__ == "__main__":
    main()
