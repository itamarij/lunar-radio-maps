"""Copy chosen rows of a full physics cache into a small cache, for fast small-scale tests on Hyak.

    python scripts/make_subset_cache.py --src data/physics_rt31 --rows hyak/sweep_rows.json --out /tmp/$USER/small

rows: JSON {"train": [...], "val": [...]} of row numbers in the full cache (the Mac's 2,000 train and
300 val maps, so the small Hyak tests run on the same maps as the Mac tests). Rows are read whole and in
order, which is fast even from gscratch. The full cache's train stats.json is reused, so every run in
the sweep standardizes its inputs the same way.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    rows = json.loads(Path(args.rows).read_text())
    t0 = time.time()
    for split in ("train", "val"):
        want = np.array(sorted(rows[split]), dtype=np.int64)          # dataset rows
        (out / split).mkdir(parents=True, exist_ok=True)
        full_index = np.load(src / split / "index.npy")                 # dataset row of each cache row
        pos = {int(v): k for k, v in enumerate(full_index)}
        missing = [int(v) for v in want if int(v) not in pos]
        if missing:
            raise SystemExit(f"{split}: {len(missing)} rows are not in the source cache, e.g. {missing[:5]}")
        r = np.array([pos[int(v)] for v in want], dtype=np.int64)       # their cache rows
        for name in ("feat", "formula", "pl", "mask"):
            a = np.load(src / split / f"{name}.npy", mmap_mode="r")
            b = np.lib.format.open_memmap(out / split / f"{name}.npy", mode="w+", dtype=a.dtype,
                                          shape=(len(r),) + a.shape[1:])
            for j, i in enumerate(r):
                b[j] = a[i]
            b.flush()
            del b
        np.save(out / split / "tx.npy", np.load(src / split / "tx.npy")[r])
        np.save(out / split / "index.npy", full_index[r])
        for f in ("info.json", "stats.json"):
            if (src / split / f).exists():
                shutil.copy(src / split / f, out / split / f)
        print(f"{split}: {len(r)} maps copied ({time.time() - t0:.0f} s)", flush=True)
    if not (out / "train" / "stats.json").exists():
        raise SystemExit("the source cache has no train/stats.json")
    (out / ".complete").touch()


if __name__ == "__main__":
    main()
