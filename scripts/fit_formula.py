"""Fit the FSPL + line-of-sight formula (lunar.formula) on train maps.

Samples a fixed fraction of each map's valid pixels, so the fit weights pixels
the same way the metric does, then solves least squares per band.

    python scripts/fit_formula.py                         # 2000 train maps
    python scripts/fit_formula.py --maps 600 --seed 1     # a different subset
"""

import argparse
import time

import numpy as np
import torch

from lunar.data import BANDS, REPO_ROOT, Split, load_metadata
from lunar.formula import TERMS, LosFormula
from lunar.physics import FREQ_HZ, LOS_FEATURES, distance_3d, fspl_db, los_features


def default_device():
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--maps", type=int, default=2000, help="train maps to fit on (0 = all)")
    p.add_argument("--pixel-frac", type=float, default=0.05, help="fraction of valid pixels per map")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits", default="train", help="comma list, e.g. train,val for the final fit")
    p.add_argument("--device", default=default_device())
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "formula_weights.json"))
    args = p.parse_args()

    load_metadata()                                   # refuses the pre-correction metadata
    rng = np.random.default_rng(args.seed)
    jobs = []
    for name in args.splits.split(","):
        split = Split(name)
        ids = np.arange(len(split)) if args.maps == 0 else rng.choice(len(split), min(args.maps, len(split)), replace=False)
        jobs += [(split, int(i)) for i in ids]

    cols = {b: {"feat": {k: [] for k in LOS_FEATURES}, "d3": [], "res": []} for b in BANDS}
    t0 = time.time()
    for n, (split, i) in enumerate(jobs, 1):
        s = split.sample(i)
        feat = los_features(s["hm"], s["tx"], s["tx_z"], device=args.device)
        d3 = distance_3d(s["hm"], s["tx"], s["tx_z"])
        for b in BANDS:
            valid = np.flatnonzero(s["mask"][b].ravel())
            pick = valid[rng.random(valid.size) < args.pixel_frac]
            cols[b]["res"].append((s["pl"][b] - fspl_db(d3, FREQ_HZ[b])).ravel()[pick])
            cols[b]["d3"].append(d3.ravel()[pick])
            for k in LOS_FEATURES:
                cols[b]["feat"][k].append(feat[k].ravel()[pick])
        if n % 250 == 0:
            print(f"  {n}/{len(jobs)} maps  ({time.time() - t0:.0f}s)", flush=True)

    rows = {b: ({k: np.concatenate(v) for k, v in cols[b]["feat"].items()},
                np.concatenate(cols[b]["d3"]), np.concatenate(cols[b]["res"])) for b in BANDS}
    info = {"splits": args.splits, "maps": len(jobs), "pixel_frac": args.pixel_frac, "seed": args.seed,
            "pixels": {b: int(rows[b][2].size) for b in BANDS}}
    model = LosFormula.fit(rows, info)

    # in-sample error on the fitting pixels, to compare against val later (overfitting check)
    for b in BANDS:
        feat, d3, res = rows[b]
        rmse = float(np.sqrt(np.mean((res - model.extra_db(feat, d3, b)) ** 2)))
        info.setdefault("fit_rmse_db", {})[b] = rmse
    model.info = info
    model.save(args.out)

    print(f"\nfit on {len(jobs)} maps, {info['pixels']['415']:,} / {info['pixels']['58']:,} pixels "
          f"({time.time() - t0:.0f}s)\n")
    print(f"{'term':<28}{'415 MHz':>10}{'5.8 GHz':>10}")
    for j, term in enumerate(TERMS):
        print(f"{term:<28}{model.weights['415'][j]:>+10.2f}{model.weights['58'][j]:>+10.2f}")
    print(f"\nRMSE on fitting pixels: 415 {info['fit_rmse_db']['415']:.2f} dB, 5.8 {info['fit_rmse_db']['58']:.2f} dB")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
