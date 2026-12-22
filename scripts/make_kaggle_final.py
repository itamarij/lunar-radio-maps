"""Kaggle leaderboard CSV (100 val maps) from the final package's networks and weights.

    python scripts/make_kaggle_final.py build/final_fixed/work/Iron-Jobes_code OUT_DIR

OUT_DIR/final.csv: the package as submitted (one of its networks was trained on val, so its score is flattered).
OUT_DIR/train_only.csv: the same weights with only the train-only network in our group.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
pkg, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
sys.path[:0] = [str(ROOT / "submission"), str(ROOT)]
from lunar.data import Split  # noqa: E402
from predictor import BANDS, Predictor, augment, rt_channels, unaugment  # noqa: E402

P = Predictor(json.load(open(ROOT / "data/metadata.json")), "mps",
              models=",".join(str(pkg / "weights" / f) for f in ("f_w64_e60_ema.pt", "final_w64_e40.pt")),
              asaf=str(pkg / "weights/asaf/cnn_K2_LAP.pt"), blend=str(pkg / "weights/blend.json"))
W = np.array([[P.weights[b][g] for g in ("ours", "asaf", "asaf_sub")] for b in BANDS])
A, net, dev = P.asaf, P.asaf.nets[0], P.device
fs = net["fs"]
rows = [r.split(",")[0] for r in open(ROOT / "data/sample_submission.csv").read().splitlines()[1:]]
pix = defaultdict(list)
for n, r in enumerate(rows):
    band, terr, tx, i = r.split("_")
    pix[f"{terr}_{tx}"].append((n, BANDS.index(band[2:]), int(i)))
sp = Split("val", ROOT / "data")
row_of = {s: i for i, s in enumerate(sp.index.sample_id.astype(str))}
val, truth = np.zeros((4, len(rows))), np.zeros(len(rows))         # train-only net, val-trained net, asaf, asaf_sub
t0 = time.time()
with torch.no_grad():
    for k, (sid, ps) in enumerate(pix.items()):
        i = row_of[sid]
        r, hm = sp.index.iloc[i], np.asarray(sp.hm[int(sp.index.iloc[i].hm_row)], np.float32)
        z, agl = float(sp.tx_heights.tx_z_m.values[i]), float(sp.tx_heights.tx_agl_m.values[i])
        feat, base = rt_channels({"hm": hm, "tx": (int(r.tx_row), int(r.tx_col)), "tx_z": z, "tx_agl": agl},
                                 P.formula, P.tables, device=str(dev))
        x = ((torch.from_numpy(feat[P.keep].astype(np.float16).astype(np.float32)).to(dev) - P.mean) / P.std)[None]
        x[:, P.zero] = 0.0
        xs, maps = torch.cat([augment([x], a, f, P.quad)[0] for a, f in P.views]), []
        for m in P.models["415"]:
            o = m(xs)[:, :2].float()
            o = torch.stack([unaugment(o[j:j + 1], a, f)[0] for j, (a, f) in enumerate(P.views)]).mean(0)
            maps.append(base + 10.0 * o.cpu().numpy())
        H, T = torch.tensor(hm, device=dev)[None], torch.tensor([[r.tx_row, r.tx_col]], dtype=torch.float32, device=dev)
        Z, G = torch.tensor([z], dtype=torch.float32, device=dev), torch.tensor([agl], dtype=torch.float32, device=dev)
        rt = A.rtfeat.raytrace_features(H, T, Z, G, fs["rt_cfg"])
        for c in (A._rt(H, T, Z, G, fs["rt_cfg"], rt=rt.clone()), rt):
            x, f = A.input_features(H, T, Z, net["formula_w"], A.hm_range, fs["names"], fs["bounce_cfg"], tx_agl=G,
                                    tx_frame=fs["tx_frame"], rt_cfg=fs["rt_cfg"], rt=c)
            m = net["model"](torch.cat([A.d4_apply(x, j) for j in A.ks]), G.expand(8)).float()
            m = torch.stack([A.d4_invert(m[j], j) for j in A.ks]).mean(0)
            maps.append(torch.stack([A.output_to_db(m[A.BANDS.index(b)], f[b][0], A.pl_range, net["residual"])
                                     for b in BANDS]).clamp(*A.pl_range).cpu().numpy())
        n, b, q = np.array(ps).T
        for j, p in enumerate(maps):
            val[j, n] = p.reshape(2, -1)[b, q]
        truth[n] = np.stack([np.asarray(sp.pl[c][i], np.float64) for c in BANDS]).reshape(2, -1)[b, q]
        if k % 20 == 19:
            print(f"{k + 1}/{len(pix)}  {time.time() - t0:.0f}s", flush=True)
is4 = np.array([r.startswith("pl415") for r in rows])
w = np.where(is4, W[0][:, None], W[1][:, None])
res = {"final": w[0] * (val[0] + val[1]) / 2 + w[1] * val[2] + w[2] * val[3], "train_only": w[0] * val[0] + w[1] * val[2] + w[2] * val[3]}
out.mkdir(parents=True, exist_ok=True)
for name, v in {"our train-only net": val[0], "our val-trained net": val[1], "asaf": val[2], "asaf_sub": val[3], **res}.items():
    e = (v - truth) ** 2
    print(f"{name:20s} 415 {e[is4].mean() ** .5:.4f}  5.8 {e[~is4].mean() ** .5:.4f}  pooled {e.mean() ** .5:.4f}")
for name, v in res.items():
    assert np.isfinite(v).all() and (v > 0).all()
    (out / f"{name}.csv").write_text("ID,PL\n" + "\n".join(f"{r},{a:.4f}" for r, a in zip(rows, v)) + "\n")
print("done")
