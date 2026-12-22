"""Fit and score the ray-tracing physics formula against FSPL and the LOS formula.

    python scripts/raytrace_formula.py --train-maps 300 --val-maps 200
    python scripts/raytrace_formula.py --train-maps 300 --val-maps 0      # all of val

Defaults are the best config so far (3.10 dB on all of val): scale256 TX frame, 2x2 receivers,
blur 0.5 / 0.4, --tx-thru and --offset-terms. Turn the last two off with --no-tx-thru, --no-offset-terms.

Fits on random train maps (a fixed pixel sample per map), scores on val maps. Every variant is
scored on the same val maps with lunar.scoring.Scorer, so the numbers compare directly.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lunar.data import BANDS, Split, default_device, load_metadata, result_json  # noqa: E402
from lunar.formula import LosFormula, design_matrix          # noqa: E402
from lunar.physics import FREQ_HZ, fspl_db, los_features     # noqa: E402
from lunar.physics_formula import GAINS, PhysicsFormula, powers    # noqa: E402
from lunar.raytrace import SlabTable, mechanisms, tx_position            # noqa: E402
from lunar.scoring import Scorer                              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def blur_arg(args):
    return None if not any(args.blur) else {"415": args.blur[0], "58": args.blur[1]}


def blur_tag(args):
    return "" if not any(args.blur) else f"_bl{args.blur[0]}_{args.blur[1]}"


def map_features(s, args, tables):
    mech = mechanisms(s["hm"], s["tx"], s["tx_z"], s["tx_agl"], device=args.device, offset=args.offset, tx_frame=args.tx_frame,
                      block=args.block, src_h=args.src_h, subpixel=args.subpixel, tx_thru=args.tx_thru, blur=blur_arg(args), tables=tables)
    feat = los_features(s["hm"], s["tx"], s["tx_z"], device=args.device)
    # the fitted LOS terms use the same shifted transmitter as the physics (the baseline does not)
    moved = args.offset != (0.0, 0.0) or args.tx_frame != "pixel"
    feat_t = feat if not (moved and args.offset_terms) else los_features(
        s["hm"], tx_position(s["tx"], s["hm"].shape, args.tx_frame, args.offset), s["tx_z"], device=args.device)
    return mech, feat, feat_t


def train_rows(args, tables):
    tag = f"v2_t{args.train_maps}_s{args.seed}_p{args.pixels}_o{args.offset[0]}_{args.offset[1]}{'_' + args.tx_frame if args.tx_frame != 'pixel' else ''}_b{args.block}_h{args.src_h}_sp{args.subpixel}{blur_tag(args)}{'_thru' if args.tx_thru else ''}{'_ot' if args.offset_terms else ''}"
    cache = Path(args.cache_dir) / f"rtf_train_{tag}.npz"
    if cache.exists():
        z = np.load(cache)
        return {b: (z[f"P{b}"], z[f"X{b}"], z[f"y{b}"]) for b in BANDS}, cache
    train = Split("train")
    rng = np.random.default_rng(args.seed)
    rows = rng.choice(len(train), args.train_maps, replace=False)
    acc = {b: ([], [], []) for b in BANDS}
    t0 = time.time()
    for n, i in enumerate(rows):
        s = train.sample(int(i))
        mech, _, feat_t = map_features(s, args, tables)
        X = design_matrix({k: v.ravel() for k, v in feat_t.items()}, mech["d3"].ravel())
        for b in BANDS:
            idx = np.flatnonzero(s["mask"][b].ravel())
            idx = rng.choice(idx, min(args.pixels, idx.size), replace=False)
            acc[b][0].append(powers(mech[b], mech["d3"]).reshape(-1, len(GAINS))[idx])
            acc[b][1].append(X[idx])
            acc[b][2].append(s["pl"][b].ravel()[idx])
        if (n + 1) % 50 == 0:
            print(f"  train features {n + 1}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    out = {b: tuple(np.concatenate(a) for a in acc[b]) for b in BANDS}
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    np.savez(cache, **{f"{k}{b}": out[b][j] for b in BANDS for j, k in enumerate("PXy")})
    return out, cache


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-maps", type=int, default=300)
    ap.add_argument("--pixels", type=int, default=4096, help="sampled valid pixels per train map and band")
    ap.add_argument("--val-maps", type=int, default=200, help="0 = all of val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0), help="TX (row, col) shift in pixels")
    ap.add_argument("--tx-frame", default="scale256", choices=["pixel", "scale256"], help="TX coordinate convention")
    ap.add_argument("--block", type=int, default=16, help="scattering patch size in pixels")
    ap.add_argument("--src-h", type=float, default=0.5, help="patch viewshed height above ground (m)")
    ap.add_argument("--subpixel", type=int, default=2, help="n x n receivers per pixel for the direct path")
    ap.add_argument("--blur", type=float, nargs=2, default=(0.5, 0.4), metavar=("S415", "S58"),
                    help="Gaussian blur sigma (pixels) of the direct-path power, per band")
    ap.add_argument("--tx-thru", action=argparse.BooleanOptionalAction, default=True, help="ground behind hills scatters too, dimmed by slab transmission")
    ap.add_argument("--offset-terms", action=argparse.BooleanOptionalAction, default=True, help="also shift the TX for the fitted LOS terms")
    ap.add_argument("--device", default=default_device(), help="default: cuda, else mps, else cpu")
    ap.add_argument("--cache-dir", default=str(ROOT / "runs" / "raytrace_cache"))
    ap.add_argument("--name", default="raytrace_blur")
    args = ap.parse_args()
    args.offset = tuple(args.offset)
    tables = {b: SlabTable(b, args.device) for b in BANDS}

    print("== train features")
    rows, cache = train_rows(args, tables)
    print(f"  {cache.name}: {rows['415'][2].size} pixels per band")
    fits = {}
    print("== fit: physics gains only (4 per band)")
    fits["physics_fit"] = PhysicsFormula.fit(rows, use_terms=False)
    print("== fit: physics gains + 11 LOS terms")
    fits["physics_fit_terms"] = PhysicsFormula.fit(rows, use_terms=True)
    for k, f in fits.items():
        f.info = {"train_maps": args.train_maps, "seed": args.seed, "pixels": args.pixels, "offset": args.offset,
                  "tx_frame": args.tx_frame, "block": args.block, "src_h": args.src_h, "subpixel": args.subpixel, "tx_thru": args.tx_thru,
                  "offset_terms": args.offset_terms, "splits": "train"}
        f.save(ROOT / "results" / f"{args.name}_{k}_weights.json")

    variants = ["fspl", "los_formula", "physics_unfitted", *fits]
    los = LosFormula.load(ROOT / "results" / "formula_weights.json")
    unfitted = PhysicsFormula.unfitted()
    meta = load_metadata()
    scorers = {v: Scorer(meta) for v in variants}
    val = Split("val")
    rows_v = np.arange(len(val)) if args.val_maps == 0 else \
        np.sort(np.random.default_rng(0).choice(len(val), args.val_maps, replace=False))
    print(f"== scoring {len(rows_v)} val maps")
    times = []
    t0 = time.time()
    for n, i in enumerate(rows_v):
        s = val.sample(int(i))
        if args.device == "mps":
            torch.mps.synchronize()
        t1 = time.time()
        mech, feat, feat_t = map_features(s, args, tables)
        times.append(time.time() - t1)
        old = los.predict(s["hm"], s["tx"], s["tx_z"], feat=feat)
        for b in BANDS:
            preds = {"fspl": fspl_db(mech["d3"], FREQ_HZ[b]), "los_formula": old[b],
                     "physics_unfitted": unfitted.predict(mech, feat, b)}
            for k, f in fits.items():
                preds[k] = f.predict(mech, feat_t, b)
            for v in variants:
                scorers[v].update(b, preds[v], s["pl"][b], s["mask"][b])
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{len(rows_v)}  {time.time() - t0:.0f}s", flush=True)

    out = {"val_maps": len(rows_v), "args": {k: v for k, v in vars(args).items()},
           "physics_ms_per_map": {"median": 1000 * float(np.median(times)), "max": 1000 * float(np.max(times))},
           "variants": {}}
    print(f"\n{'variant':20s} {'415':>7s} {'5.8':>7s} {'combined':>9s}")
    for v in variants:
        r = scorers[v].results()
        out["variants"][v] = r
        pb = r["per_band"]
        print(f"{v:20s} {pb['415']['rmse_db_masked']:7.3f} {pb['58']['rmse_db_masked']:7.3f} {r['combined_rmse_db_masked']:9.3f}")
    print(f"physics time per map: median {out['physics_ms_per_map']['median']:.0f} ms")
    path = ROOT / "results" / f"{args.name}_val{'' if args.val_maps == 0 else args.val_maps}.json"
    path.write_text(result_json(out))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
