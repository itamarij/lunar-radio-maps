"""Score the FSPL + line-of-sight formula on a split, with error breakdowns.

    python scripts/eval_formula.py                        # full val
    python scripts/eval_formula.py --weights other.json --out other_val.json
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from lunar.data import BAND_NAME, BANDS, REPO_ROOT, Split, load_metadata, result_json
from lunar.formula import LosFormula
from lunar.physics import distance_3d, los_features
from lunar.scoring import Scorer

GROUPS = {
    "line of sight": lambda f, d: f["n_bumps"] == 0,
    "1 bump": lambda f, d: f["n_bumps"] == 1,
    "2-4 bumps": lambda f, d: (f["n_bumps"] >= 2) & (f["n_bumps"] <= 4),
    "5+ bumps": lambda f, d: f["n_bumps"] >= 5,
    "d < 30 m": lambda f, d: d < 30,
    "d 30-100 m": lambda f, d: (d >= 30) & (d < 100),
    "d 100-200 m": lambda f, d: (d >= 100) & (d < 200),
    "d 200+ m": lambda f, d: d >= 200,
}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", default=str(REPO_ROOT / "results" / "formula_weights.json"))
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    meta = load_metadata()
    model = LosFormula.load(args.weights)
    split = Split(args.split)
    n = min(args.limit, len(split)) if args.limit else len(split)
    scorer = Scorer(meta)
    grp = {b: {g: [0.0, 0] for g in list(GROUPS) + ["single-TX terrains", "51-TX terrains"]} for b in BANDS}
    times, nonfinite = [], 0

    t0 = time.time()
    for i in range(n):
        s = split.sample(i)
        if args.device == "mps":
            torch.mps.synchronize()
        tp = time.perf_counter()
        feat = los_features(s["hm"], s["tx"], s["tx_z"], device=args.device)
        preds = model.predict(s["hm"], s["tx"], s["tx_z"], feat=feat)
        times.append(time.perf_counter() - tp)
        d3 = distance_3d(s["hm"], s["tx"], s["tx_z"])
        for b in BANDS:
            pred, target, mask = preds[b], s["pl"][b], s["mask"][b]
            nonfinite += int((~np.isfinite(pred)).sum())
            scorer.update(b, pred, target, mask)
            se = (pred.astype(np.float64) - target) ** 2
            for g, fn in GROUPS.items():
                m = mask & fn(feat, d3)
                grp[b][g][0] += float(se[m].sum()); grp[b][g][1] += int(m.sum())
            g = "51-TX terrains" if s["group"] == "multi" else "single-TX terrains"
            grp[b][g][0] += float(se[mask].sum()); grp[b][g][1] += int(mask.sum())
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n} samples  ({time.time() - t0:.0f}s)", flush=True)

    report = {"model": "los_formula", "weights": str(args.weights), "split": args.split, "samples": n,
              **scorer.results()}
    if nonfinite:
        raise AssertionError(f"{nonfinite} non-finite predicted pixels")
    times_ms = np.array(times[1:]) * 1000          # first map includes warm-up
    report["predict_ms_per_sample"] = {"device": args.device, "median": float(np.median(times_ms)),
                                       "p99": float(np.percentile(times_ms, 99)), "max": float(times_ms.max())}
    report["groups"] = {b: {g: {"rmse_db": (v[0] / v[1]) ** 0.5 if v[1] else None, "share": v[1] / scorer.n_valid[b]}
                            for g, v in grp[b].items()} for b in BANDS}

    print(f"\nLOS formula on {args.split} ({n} samples)\n")
    print(f"{'band':<9}{'official':>10}{'direct':>10}{'bias':>9}{'median map':>12}{'worst map':>11}")
    for b in BANDS:
        r = report["per_band"][b]
        r["worst_map_sample_id"] = str(split.index.sample_id.iloc[r["worst_map_index"]])
        print(f"{BAND_NAME[b]:<9}{r['rmse_db_masked']:>10.3f}{r['rmse_db_masked_direct']:>10.3f}"
              f"{r['bias_db']:>+9.2f}{r['per_map_rmse_median']:>12.2f}{r['per_map_rmse_worst']:>11.2f}")
    print(f"\ncombined (50/50): {report['combined_rmse_db_masked']:.3f} dB    official vs direct agree")
    t = report["predict_ms_per_sample"]
    print(f"predict time per sample (both bands, {t['device']}): median {t['median']:.0f} ms, "
          f"p99 {t['p99']:.0f} ms, max {t['max']:.0f} ms")
    print(f"\n{'pixel group':<22}{'415 MHz':>9}{'share':>7}{'5.8 GHz':>9}{'share':>7}")
    for g in report["groups"]["415"]:
        a, c = report["groups"]["415"][g], report["groups"]["58"][g]
        fmt = lambda x: f"{x['rmse_db']:>9.2f}{x['share']:>7.0%}" if x["rmse_db"] is not None else f"{'-':>9}{'':>7}"
        print(f"{g:<22}{fmt(a)}{fmt(c)}")

    out = Path(args.out) if args.out else REPO_ROOT / "results" / f"formula_{args.split}.json"
    out.write_text(result_json(report))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
