"""Score saved val predictions exactly as the Kaggle board does, and show how much a ~30-map public subset varies.

    python scripts/kaggle_check.py --data-root data outputs/blend_X/ours [more folders...]

The board scores the pixels listed in sample_submission.csv (100 val maps, 4,000 valid pixels per map
and band) with plain RMSE pooled over both bands. The public board uses about 30% of them, so this
also reports the 5th-95th percentile of the score over random 30-map subsets.
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np


def pred_dir(folder):
    sub = os.path.join(folder, "predictions")
    return sub if os.path.isdir(sub) else folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--public-maps", type=int, default=30)
    ap.add_argument("--draws", type=int, default=5000)
    args = ap.parse_args()

    pix = defaultdict(list)                      # (band, sample_id) -> flat pixel indices
    with open(os.path.join(args.data_root, "sample_submission.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            band, terr, tx, idx = r["ID"].split("_")
            pix[(band[2:], f"{terr}_{tx}")].append(int(idx))
    with open(os.path.join(args.data_root, "val_index.csv"), newline="") as fh:
        row_of = {r["sample_id"]: i for i, r in enumerate(csv.DictReader(fh))}
    truth = {b: np.load(os.path.join(args.data_root, f"val_pl{b}.npy"), mmap_mode="r") for b in ("415", "58")}
    sids = sorted({s for _, s in pix})

    for folder in args.folders:
        d = pred_dir(folder)
        per_map = []                             # summed squared error and count per map, both bands
        band_se = defaultdict(float); band_n = defaultdict(int)
        for s in sids:
            se, n = 0.0, 0
            for b in ("415", "58"):
                p = np.load(os.path.join(d, f"pl{b}_{s}.npy")).astype(np.float64).reshape(-1)
                t = np.asarray(truth[b][row_of[s]], np.float64).reshape(-1)
                i = np.array(pix[(b, s)])
                e = p[i] - t[i]
                se += e @ e; n += len(i); band_se[b] += e @ e; band_n[b] += len(i)
            per_map.append((se, n))
        se, n = np.array(per_map).T
        full = np.sqrt(se.sum() / n.sum())
        rng = np.random.default_rng(0)
        draws = np.array([np.sqrt(se[k].sum() / n[k].sum()) for k in
                          (rng.choice(len(sids), args.public_maps, replace=False) for _ in range(args.draws))])
        bands = "  ".join(f"{b}: {np.sqrt(band_se[b] / band_n[b]):.4f}" for b in ("415", "58"))
        print(f"{folder}\n  Kaggle metric on all 100 maps: {full:.4f}   ({bands})")
        print(f"  random {args.public_maps}-map subsets: median {np.median(draws):.4f}, 5-95% "
              f"[{np.percentile(draws, 5):.4f}, {np.percentile(draws, 95):.4f}], "
              f"share at or below 2.084: {(draws <= 2.084).mean():.1%}")


if __name__ == "__main__":
    main()
