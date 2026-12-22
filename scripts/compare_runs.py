"""Paired comparison of trained runs on the cached val maps, plus an error breakdown of the first run.

    python scripts/compare_runs.py x_combo t_ctrl t_swa --tta

Every run is scored on the same maps in one pass. For each run against the first, the RMSE difference
gets a 95% interval from a bootstrap over terrains: val maps share terrains (several transmitters per
terrain), so resampling maps would understate the noise. The mean of all runs (an ensemble) is scored too.

--breakdown adds, for the first run: error on line-of-sight, shadow, and border pixels, by distance from
the transmitter, and a noise-floor estimate from the residuals' spatial correlation. Monte Carlo noise in
the labels is independent from pixel to pixel, so it shows up only at lag 0 of the residual variogram.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lunar.data import BANDS, REPO_ROOT, default_device  # noqa: E402
from lunar.training import CachedMaps, quad_range  # noqa: E402
from train import build_model, kept_channels, predict  # noqa: E402


def load_run(spec, device):
    """spec: a run name (its best.pt), name:last (the final weights in last.pt), or name:swa (the final
    SWA average in last.pt, batch-norm statistics included)."""
    name, _, which = spec.partition(":")
    best = torch.load(REPO_ROOT / "runs" / name / "best.pt", map_location=device, weights_only=False)
    cfg = json.loads((REPO_ROOT / "runs" / name / "config.json").read_text())
    cfg.setdefault("widths", ""); cfg.setdefault("aux_mask", 0.0); cfg.setdefault("drop", "")
    m = build_model(cfg, best["stats"]).to(device)
    if which:
        last = torch.load(REPO_ROOT / "runs" / name / "last.pt", map_location=device, weights_only=False)
        sd = last["model"] if which == "last" else \
            {k[len("module."):]: v for k, v in last["swa"].items() if k.startswith("module.")}
        m.load_state_dict(sd)
    else:
        m.load_state_dict(best["model"])
    ck = best
    return m.eval(), cfg, ck["stats"]


def terrain_bootstrap(se, n, terrain, reps=2000, seed=0):
    """se, n: (runs, maps, bands) squared-error sums and pixel counts. Returns combined RMSE per run for
    `reps` resamples of the terrains, shape (reps, runs)."""
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(terrain, return_inverse=True)
    se_t = np.zeros((se.shape[0], len(ids), se.shape[2])); n_t = np.zeros((len(ids), se.shape[2]))
    np.add.at(se_t, (slice(None), inv), se)
    np.add.at(n_t, inv, n[0])
    out = np.empty((reps, se.shape[0]))
    for r in range(reps):
        w = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids)).astype(float)
        rmse = np.sqrt(np.einsum("t,rtb->rb", w, se_t) / (w @ n_t))
        out[r] = rmse.mean(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--breakdown", action="store_true", help="error breakdown for the first run")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args()
    device = torch.device(args.device)

    loaded = [load_run(r, device) for r in args.runs]
    stats = loaded[0][2]
    keep = kept_channels(loaded[0][1], stats)
    for r, (_, c, s) in zip(args.runs, loaded):
        if s != stats or kept_channels(c, s) != keep:
            raise ValueError(f"{r} uses a different cache or inputs than {args.runs[0]}")
    cache = Path(loaded[0][1].get("cache", "data/physics_rt31"))
    from train import extras
    val = CachedMaps(cache / "val", stats, inputs=loaded[0][1]["inputs"], channels=keep, extra=extras(loaded[0][1]))
    dl = torch.utils.data.DataLoader(val, batch_size=args.batch, num_workers=2)
    quad = quad_range(keep)
    base_const = torch.tensor([stats["pl_mean_db"][b] for b in BANDS], device=device)[None, :, None, None]

    R, M = len(loaded) + 1, len(val)          # +1: the mean of all runs
    se, n = np.zeros((R, M, len(BANDS))), np.zeros((R, M, len(BANDS)))
    rows = np.zeros(M, int)
    brk = {}                                   # breakdown accumulators for run 0
    names = stats["channels"]
    lit_i = keep.index("lit_frac") if "lit_frac" in keep else None
    dist_i = keep.index("log10_dist")
    lags = (1, 2, 3, 4)
    vg = np.zeros((len(BANDS), len(lags))); vg_n = np.zeros((len(BANDS), len(lags)))
    i0 = 0
    with torch.no_grad():
        for batch in dl:
            preds = [predict(m, batch, base_const, c["residual"], device, tta=args.tta, quad=quad).float().cpu()
                     for m, c, _ in loaded]
            preds.append(torch.stack(preds).mean(0))
            pl, mask = batch["pl"].double(), batch["mask"].double()
            b = pl.shape[0]
            rows[i0:i0 + b] = batch["row"].numpy()
            for r, p in enumerate(preds):
                se[r, i0:i0 + b] = (((p.double() - pl) ** 2) * mask).sum((2, 3)).numpy()
                n[r, i0:i0 + b] = mask.sum((2, 3)).numpy()
            if args.breakdown:
                res = (preds[0].double() - pl).numpy(); mk = mask.numpy().astype(bool)
                x = batch["x"]
                uns = lambda i, nm: (x[:, i] * stats["channel_std"][names.index(nm)]
                                     + stats["channel_mean"][names.index(nm)]).numpy()
                dist = 10 ** uns(dist_i, "log10_dist")
                if lit_i is not None:
                    lit = uns(lit_i, "lit_frac") > 0.5
                    # border: a pixel whose 3x3 neighbourhood has both lit and shadow pixels
                    pad = np.pad(lit, ((0, 0), (1, 1), (1, 1)), mode="edge")
                    nb = [pad[:, 1 + dy:257 + dy, 1 + dx:257 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
                    border = np.any(nb, 0) & ~np.all(nb, 0)
                    region = np.where(border, 2, np.where(lit, 0, 1))
                else:
                    region = np.zeros_like(dist, int)
                dbin = np.digitize(dist, [10, 25, 50, 100, 200])
                for k, band in enumerate(BANDS):
                    e2, mm = res[:, k] ** 2, mk[:, k]
                    for key, lab in (("region", region), ("dist", dbin)):
                        for v in np.unique(lab[mm]):
                            sel = mm & (lab == v)
                            d = brk.setdefault((band, key, int(v)), [0.0, 0])
                            d[0] += e2[sel].sum(); d[1] += sel.sum()
                    for li, h in enumerate(lags):    # semivariogram along rows and columns
                        for a, bb, ma, mb in ((res[:, k, :, h:], res[:, k, :, :-h], mk[:, k, :, h:], mk[:, k, :, :-h]),
                                              (res[:, k, h:], res[:, k, :-h], mk[:, k, h:], mk[:, k, :-h])):
                            both = ma & mb
                            vg[k, li] += 0.5 * ((a - bb)[both] ** 2).sum(); vg_n[k, li] += both.sum()
            i0 += b

    index = np.load(cache / "val" / "index.npy")        # cache row -> row of data/val_index.csv
    terrain = pd.read_csv(REPO_ROOT / "data" / "val_index.csv", dtype=str)["terrain_id"].to_numpy()[index[rows]]
    labels = list(args.runs) + ["mean of all"]
    rmse = np.sqrt(se.sum(1) / n.sum(1))
    boot = terrain_bootstrap(se, n, terrain)
    print(f"{M} val maps on {len(set(terrain))} terrains, TTA {'on' if args.tta else 'off'}\n")
    print(f"{'run':<16}{'415':>8}{'5.8':>8}{'combined':>10}   vs {args.runs[0]} (95% terrain bootstrap)")
    for r, lab in enumerate(labels):
        d = boot[:, r] - boot[:, 0]
        diff = "" if r == 0 else f"   {rmse[r].mean() - rmse[0].mean():+.4f}  [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]"
        print(f"{lab:<16}{rmse[r, 0]:8.4f}{rmse[r, 1]:8.4f}{rmse[r].mean():10.4f}{diff}")

    if args.breakdown:
        print(f"\nbreakdown for {args.runs[0]}: RMSE dB, share of pixels, share of squared error")
        for band_i, band in enumerate(BANDS):
            tot = sum(v[0] for (bd, key, _), v in brk.items() if bd == band and key == "dist")
            npx = sum(v[1] for (bd, key, _), v in brk.items() if bd == band and key == "dist")
            print(f"  {band}:")
            for key, names_ in (("region", ["line of sight", "shadow", "border"]),
                                ("dist", ["<10 m", "10-25 m", "25-50 m", "50-100 m", "100-200 m", ">200 m"])):
                for v, nm in enumerate(names_):
                    if (band, key, v) in brk:
                        e, c = brk[(band, key, v)]
                        print(f"    {nm:<14}{np.sqrt(e / c):7.3f}{c / npx:8.1%}{e / tot:8.1%}")
            g = vg[band_i] / vg_n[band_i]
            # straight-line fit of the semivariogram over lags 1-4, extrapolated to lag 0: the nugget
            slope, nugget = np.polyfit(np.array(lags, float), g, 1)
            mse = tot / npx
            print(f"    semivariogram lags 1-4: " + " ".join(f"{v:.3f}" for v in g)
                  + f"  -> nugget {nugget:.3f} dB^2 = {nugget / mse:.0%} of MSE {mse:.3f}; "
                  f"RMSE without it {np.sqrt(max(mse - nugget, 0)):.3f} dB")


if __name__ == "__main__":
    main()
