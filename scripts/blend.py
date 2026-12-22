"""Fit per-band blend weights for several models from their saved val predictions, and test them honestly.

    python scripts/blend.py --data-root data ours=outputs/val_ours asaf=outputs/val_asaf \
        --out weights/blend.json

For submission/predictor.py, name the members after its groups: ours and asaf.
Each NAME=FOLDER is a run_submission.py output folder (its predictions/ subfolder) or a predictions
folder itself. NAME=FOLDER1+FOLDER2+... scores the plain mean of several folders as one member, as
the predictor's groups average their checkpoints. Only samples present in every folder are used. Per band, the weights minimize the pooled
masked squared error (the ranking metric's numerator); they are non-negative and add up to 1.

Reported per band and combined (the mean of the two bands, as in our other scripts):
    each model alone, the plain mean, and the fitted blend on the same maps (in-sample);
    the fitted blend under 5-fold cross-validation over terrains (weights fitted on 4/5 of the
    terrains, scored on the rest): the honest number, since in-sample weights fit val noise;
    a 95% interval for (blend - best single model) from a bootstrap over terrains.
Val maps share terrains, so everything resamples or splits whole terrains, never single maps.
"""
import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np

BANDS = ("415", "58")
GRID = (256, 256)


def pred_dir(folder):
    sub = os.path.join(folder, "predictions")
    return sub if os.path.isdir(sub) else folder


def fit_weights(G, c):
    """Non-negative weights adding up to 1 that minimize w'Gw - 2w'c: the best sum-to-one
    least-squares fit over every subset of members (few members, so this is exact and fast)."""
    k = len(c)
    best, best_w = np.inf, None
    for r in range(1, k + 1):
        for sub in itertools.combinations(range(k), r):
            s = list(sub)
            A = np.zeros((r + 1, r + 1))
            A[:r, :r] = 2 * G[np.ix_(s, s)]
            A[:r, r] = 1
            A[r, :r] = 1
            rhs = np.concatenate([2 * c[s], [1.0]])
            try:
                sol = np.linalg.solve(A, rhs)[:r]
            except np.linalg.LinAlgError:
                continue
            if (sol < -1e-12).any():
                continue
            w = np.zeros(k)
            w[s] = np.clip(sol, 0, None)
            w /= w.sum()
            loss = w @ G @ w - 2 * w @ c
            if loss < best:
                best, best_w = loss, w
    return best_w


def mse(w, G, c, tt, n):
    return (w @ G @ w - 2 * w @ c + tt) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("members", nargs="+", help="NAME=FOLDER, two or more")
    ap.add_argument("--data-root", required=True, help="folder with val_index.csv, val_pl*.npy, val_mask*.npy")
    ap.add_argument("--split", default="val")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="", help="write the fitted weights here (JSON, read by submission/predictor.py)")
    args = ap.parse_args()

    names, folders = zip(*(m.split("=", 1) for m in args.members))
    dirs = [[pred_dir(f) for f in spec.split("+")] for spec in folders]

    def load(member_dirs, b, sid):
        return np.mean([np.load(os.path.join(d, f"pl{b}_{sid}.npy")).astype(np.float64) for d in member_dirs], 0)
    with open(os.path.join(args.data_root, f"{args.split}_index.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    use = [i for i, r in enumerate(rows)
           if all(os.path.exists(os.path.join(d, f"pl{b}_{r['sample_id']}.npy")) for m in dirs for d in m for b in BANDS)]
    if not use:
        sys.exit("no sample has predictions in every folder")
    terr_ids = sorted({rows[i]["terrain_id"] for i in use})
    tix = {t: j for j, t in enumerate(terr_ids)}
    K, T = len(names), len(terr_ids)

    # Per terrain and band: Gram matrix of the predictions, their products with the target, the target's
    # square sum and the pixel count over valid pixels. Every blend's error follows from these.
    G = np.zeros((len(BANDS), T, K, K)); C = np.zeros((len(BANDS), T, K))
    TT = np.zeros((len(BANDS), T)); N = np.zeros((len(BANDS), T))
    for bi, b in enumerate(BANDS):
        target = np.load(os.path.join(args.data_root, f"{args.split}_pl{b}.npy"), mmap_mode="r")
        masks = np.load(os.path.join(args.data_root, f"{args.split}_mask{b}.npy"), mmap_mode="r")
        for i in use:
            sid, t = rows[i]["sample_id"], tix[rows[i]["terrain_id"]]
            valid = np.unpackbits(np.asarray(masks[i])).reshape(GRID).astype(bool)
            y = np.asarray(target[i], np.float64)[valid]
            P = np.stack([load(m, b, sid)[valid] for m in dirs])
            G[bi, t] += P @ P.T; C[bi, t] += P @ y; TT[bi, t] += y @ y; N[bi, t] += valid.sum()

    def scores(sel, weights):
        """Combined RMSE (mean over bands) for terrain selection sel (weights per terrain) and per-band weights."""
        out = []
        for bi in range(len(BANDS)):
            g, c = np.tensordot(sel, G[bi], 1), sel @ C[bi]
            out.append(np.sqrt(mse(weights[bi], g, c, sel @ TT[bi], sel @ N[bi])))
        return np.array(out)

    ones = np.ones(T)
    fitted = [fit_weights(G[bi].sum(0), C[bi].sum(0)) for bi in range(len(BANDS))]
    options = {n: [np.eye(K)[k]] * len(BANDS) for k, n in enumerate(names)}
    options["plain mean"] = [np.full(K, 1 / K)] * len(BANDS)
    options["fitted blend"] = fitted
    table = {k: scores(ones, w) for k, w in options.items()}

    # cross-validated blend: weights from the other folds' terrains
    rng = np.random.default_rng(0)
    fold = rng.permutation(T) % args.folds
    se_cv = np.zeros(len(BANDS)); n_cv = np.zeros(len(BANDS))
    for f in range(args.folds):
        tr, te = (fold != f).astype(float), (fold == f).astype(float)
        for bi in range(len(BANDS)):
            w = fit_weights(np.tensordot(tr, G[bi], 1), tr @ C[bi])
            se_cv[bi] += mse(w, np.tensordot(te, G[bi], 1), te @ C[bi], te @ TT[bi], te @ N[bi]) * (te @ N[bi])
            n_cv[bi] += te @ N[bi]
    table["fitted blend, 5-fold CV"] = np.sqrt(se_cv / n_cv)

    best_single = min(names, key=lambda n: table[n].mean())
    print(f"{len(use)} {args.split} samples on {T} terrains, members: {', '.join(names)}\n")
    print(f"{'':<26}{'415':>8}{'5.8':>8}{'combined':>10}   vs best single ({best_single})")
    for k, v in table.items():
        d = "" if k == best_single else f"   {v.mean() - table[best_single].mean():+.4f}"
        print(f"{k:<26}{v[0]:8.4f}{v[1]:8.4f}{v.mean():10.4f}{d}")
    for bi, b in enumerate(BANDS):
        print(f"weights {b}: " + "  ".join(f"{n} {w:.3f}" for n, w in zip(names, fitted[bi])))

    # bootstrap over terrains: blend (full-data weights) and plain mean against the best single model
    for k in ("fitted blend", "plain mean"):
        d = np.empty(args.boot)
        for r in range(args.boot):
            sel = np.bincount(rng.integers(T, size=T), minlength=T).astype(float)
            d[r] = scores(sel, options[k]).mean() - scores(sel, options[best_single]).mean()
        print(f"{k} - {best_single}: 95% terrain bootstrap [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]")

    if args.out:
        spec = {"members": list(names), "weights": {b: [float(x) for x in fitted[bi]] for bi, b in enumerate(BANDS)},
                "fit": {"split": args.split, "samples": len(use), "terrains": T,
                        "rmse": {k: [float(x) for x in v] for k, v in table.items()}}}
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write(json.dumps(spec, indent=2) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
