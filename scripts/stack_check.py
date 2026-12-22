"""Post-hoc checks on two models' saved val predictions (run_submission.py output folders).

    python scripts/stack_check.py --data-root data A=outputs/blend_X/ours B=outputs/blend_X/asaf

Everything is scored with 5-fold cross-validation over terrains (fit on 4/5 of the terrains, score on the
rest), so a gain here is an honest estimate, not val noise. Reported per band and combined (mean of bands):
  1. A alone, B alone, and the global blend (one weight per band, as blend.py).
  2. A region-dependent blend: the weight on B is a ridge-regularized linear function of a few per-pixel
     bins (distance from the TX, excess loss over free space, and |A - B|). With --bias, a per-bin additive
     correction is fitted too (a post-hoc bias correction).
  3. The shared tail: how much of A's squared error on pixels off by 5 dB or more falls on pixels where B
     is also off by 5 dB or more (in the same direction), which no blend can fix.
  4. Tail clustering: how often a tail pixel of the blend has a tail pixel among its 8 neighbors, against
     the rate expected if tail pixels were scattered at random.
Only numpy is needed; the per-pixel features come from the predictions and the TX position alone.
"""
import argparse
import csv
import os

import numpy as np

BANDS = ("415", "58")
FREQ = {"415": 415e6, "58": 5.8e9}
GRID = 256


def pred_dir(folder):
    sub = os.path.join(folder, "predictions")
    return sub if os.path.isdir(sub) else folder


def fspl(d, f):
    return 20 * np.log10(4 * np.pi * d * f / 299792458.0)


def bins(d, excess, dis):
    """One-hot bin index per pixel: 4 distance x 4 excess-loss x 3 disagreement = 48 bins."""
    db = np.digitize(d, [25, 60, 120])
    eb = np.digitize(excess, [3, 10, 25])
    sb = np.digitize(dis, [1, 3])
    return db * 12 + eb * 3 + sb


NB = 48


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("members", nargs=2, help="A=FOLDER B=FOLDER")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--ridge", type=float, nargs="+", default=[1e3, 1e4, 1e5, 1e6])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    (na, fa), (nb, fb) = (m.split("=", 1) for m in args.members)
    da, db_ = pred_dir(fa), pred_dir(fb)

    with open(os.path.join(args.data_root, f"{args.split}_index.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    use = [i for i, r in enumerate(rows) if all(os.path.exists(os.path.join(d, f"pl{b}_{r['sample_id']}.npy"))
                                                 for d in (da, db_) for b in BANDS)]
    if args.limit:
        use = use[:args.limit]
    terr = sorted({rows[i]["terrain_id"] for i in use})
    tix = {t: j for j, t in enumerate(terr)}
    T = len(terr)
    rng = np.random.default_rng(0)
    fold = rng.permutation(T) % args.folds
    rr, cc = np.mgrid[:GRID, :GRID]

    # Per band and terrain: normal equations for r = y - A on features [ (B-A) one-hot bins | one-hot bins ],
    # plus the plain sums for the global blend and the single models.
    P = 2 * NB
    ZZ = np.zeros((2, T, P, P)); Zr = np.zeros((2, T, P)); rr2 = np.zeros((2, T)); N = np.zeros((2, T))
    gAA = np.zeros((2, T)); gAB = np.zeros((2, T)); gBB = np.zeros((2, T))   # sums of e_A^2, e_A e_B, e_B^2
    tail = np.zeros((2, 4))           # A tail SE, of which shared; B tail SE, of which shared
    clus = np.zeros((2, 3))           # tail pixels, tail pixels with a tail neighbor, tail fraction sum
    for bi, b in enumerate(BANDS):
        target = np.load(os.path.join(args.data_root, f"{args.split}_pl{b}.npy"), mmap_mode="r")
        masks = np.load(os.path.join(args.data_root, f"{args.split}_mask{b}.npy"), mmap_mode="r")
        for i in use:
            r = rows[i]; sid = r["sample_id"]; t = tix[r["terrain_id"]]
            valid = np.unpackbits(np.asarray(masks[i])).reshape(GRID, GRID).astype(bool)
            y = np.asarray(target[i], np.float64)
            A = np.load(os.path.join(da, f"pl{b}_{sid}.npy")).astype(np.float64)
            B = np.load(os.path.join(db_, f"pl{b}_{sid}.npy")).astype(np.float64)
            d = np.maximum(np.hypot(rr - int(r["tx_row"]), cc - int(r["tx_col"])), 1.0)
            k = bins(d, 0.5 * (A + B) - fspl(d, FREQ[b]), np.abs(A - B))[valid]
            a, bb, yy = A[valid], B[valid], y[valid]
            res, dif = yy - a, bb - a
            Z = np.zeros((len(k), P))
            Z[np.arange(len(k)), k] = dif
            Z[np.arange(len(k)), NB + k] = 1.0
            ZZ[bi, t] += Z.T @ Z; Zr[bi, t] += Z.T @ res; rr2[bi, t] += res @ res; N[bi, t] += len(k)
            ea, eb = a - yy, bb - yy
            gAA[bi, t] += ea @ ea; gAB[bi, t] += ea @ eb; gBB[bi, t] += eb @ eb
            ta, tb = np.abs(ea) >= 5, np.abs(eb) >= 5
            both = ta & tb & (np.sign(ea) == np.sign(eb))
            tail[bi] += [(ea[ta] ** 2).sum(), (ea[both] ** 2).sum(), (eb[tb] ** 2).sum(), (eb[both] ** 2).sum()]
            em = np.zeros((GRID, GRID), bool)
            em[valid] = np.abs(0.5 * (ea + eb)) >= 5
            pad = np.pad(em, 1)
            nb8 = sum(pad[1 + dy:GRID + 1 + dy, 1 + dx:GRID + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                      if dy or dx)
            clus[bi] += [em.sum(), (em & (nb8 > 0)).sum(), em.sum() / max(valid.sum(), 1) * em.sum()]

    def global_w(sel, bi):
        aa, ab, bb_ = sel @ gAA[bi], sel @ gAB[bi], sel @ gBB[bi]
        return float(np.clip((aa - ab) / max(aa - 2 * ab + bb_, 1e-9), 0, 1))

    def mse_global(sel, bi, w):
        return (sel @ ((1 - w) ** 2 * gAA[bi] + 2 * w * (1 - w) * gAB[bi] + w ** 2 * gBB[bi])) / (sel @ N[bi])

    out = {}
    se = {k: np.zeros(2) for k in ["A", "B", "global"] + [f"region l={l:g}" for l in args.ridge]
          + [f"region+bias l={l:g}" for l in args.ridge]}
    n = np.zeros(2)
    for f in range(args.folds):
        tr, te = (fold != f).astype(float), (fold == f).astype(float)
        for bi in range(2):
            nte = te @ N[bi]; n[bi] += nte
            se["A"][bi] += mse_global(te, bi, 0.0) * nte
            se["B"][bi] += mse_global(te, bi, 1.0) * nte
            w = global_w(tr, bi)
            se["global"][bi] += mse_global(te, bi, w) * nte
            Ztr, ztr = np.tensordot(tr, ZZ[bi], 1), tr @ Zr[bi]
            Zte, zte, rte = np.tensordot(te, ZZ[bi], 1), te @ Zr[bi], te @ rr2[bi]
            for lam in args.ridge:
                for tag, cols in (("region", slice(0, NB)), ("region+bias", slice(0, P))):
                    idx = np.arange(P)[cols]
                    # ridge toward the global weight on the B-A columns, toward 0 on the bias columns
                    prior = np.zeros(P); prior[:NB] = w
                    M = Ztr[np.ix_(idx, idx)] + lam * np.eye(len(idx))
                    beta = np.linalg.solve(M, ztr[idx] - Ztr[np.ix_(idx, idx)] @ prior[idx] + 0) + prior[idx]
                    # residual SE on test: |r - Z beta|^2 = rr - 2 beta'Zr + beta'ZZ beta
                    s = rte - 2 * beta @ zte[idx] + beta @ Zte[np.ix_(idx, idx)] @ beta
                    se[f"{tag} l={lam:g}"][bi] += s
    print(f"{len(use)} {args.split} samples on {T} terrains; A={na}, B={nb}; {args.folds}-fold CV over terrains\n")
    print(f"{'':<24}{'415':>8}{'5.8':>8}{'combined':>10}   vs global blend")
    g = np.sqrt(se["global"] / n).mean()
    for k, v in se.items():
        rm = np.sqrt(v / n)
        print(f"{k:<24}{rm[0]:8.4f}{rm[1]:8.4f}{rm.mean():10.4f}   {rm.mean() - g:+.4f}")
    print()
    for bi, b in enumerate(BANDS):
        a_t, a_s, b_t, b_s = tail[bi]
        tot_a = gAA[bi].sum()
        print(f"{b}: A's tail (|e|>=5 dB) is {a_t / tot_a:.1%} of A's SE; {a_s / a_t:.1%} of it is shared with B "
              f"(B: {b_s / b_t:.1%} shared)")
        tp, tn, exp = clus[bi]
        print(f"{b}: blend tail pixels with a tail neighbor: {tn / tp:.1%}  (random placement would give about "
              f"{1 - (1 - exp / tp) ** 8:.1%})")


if __name__ == "__main__":
    main()
