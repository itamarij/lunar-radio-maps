"""Score the free-space pathloss (FSPL) baseline on a split.

The "model" predicts FSPL at every pixel from the 3D distance to the transmitter.
It knows nothing about terrain blocking, reflections, or scattering, and it is
not trained. Its score is the floor any real model has to beat.

Scoring uses lunar.scoring.Scorer: the official MetricAccumulator and a direct
masked RMSE, which must agree.

    python scripts/eval_fspl.py                  # full val split
    python scripts/eval_fspl.py --limit 50       # quick check
"""

import argparse
import json
import time
from pathlib import Path

from lunar.data import BAND_NAME, BANDS, REPO_ROOT, Split, load_metadata
from lunar.physics import FREQ_HZ, RX_HEIGHT_M, distance_3d, fspl_db
from lunar.scoring import Scorer


def check_constants(meta):
    # physics.py hardcodes these. Fail loudly if the dataset ever disagrees.
    for b in BANDS:
        assert FREQ_HZ[b] == meta["bands_hz"][b], f"frequency mismatch for band {b}"
    assert RX_HEIGHT_M == meta["simulation"]["rx_height_m_agl"], "RX height mismatch"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--limit", type=int, default=0, help="score only the first N samples")
    p.add_argument("--out", default=None, help="JSON path (default results/fspl_<split>.json)")
    args = p.parse_args()

    meta = load_metadata()
    check_constants(meta)
    split = Split(args.split)
    n = min(args.limit, len(split)) if args.limit else len(split)
    scorer = Scorer(meta)

    t0 = time.time()
    for i in range(n):
        s = split.sample(i)
        d = distance_3d(s["hm"], s["tx"], s["tx_z"])
        for b in BANDS:
            scorer.update(b, fspl_db(d, FREQ_HZ[b]), s["pl"][b], s["mask"][b])
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n} samples  ({time.time() - t0:.0f}s)", flush=True)

    report = {"model": "fspl", "split": args.split, "samples": n, **scorer.results()}
    print(f"\nFSPL baseline on {args.split} ({n} samples)\n")
    print(f"{'band':<9}{'official':>10}{'direct':>10}{'bias':>9}{'median map':>12}{'worst map':>11}")
    for b in BANDS:
        r = report["per_band"][b]
        r["worst_map_sample_id"] = str(split.index.sample_id.iloc[r["worst_map_index"]])
        print(f"{BAND_NAME[b]:<9}{r['rmse_db_masked']:>10.3f}{r['rmse_db_masked_direct']:>10.3f}"
              f"{r['bias_db']:>+9.2f}{r['per_map_rmse_median']:>12.2f}{r['per_map_rmse_worst']:>11.2f}")
    print(f"\ncombined (50/50): {report['combined_rmse_db_masked']:.3f} dB    "
          f"official vs direct agree on both bands    {time.time() - t0:.0f}s")

    out = Path(args.out) if args.out else REPO_ROOT / "results" / f"fspl_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
