"""Write the Kaggle leaderboard CSV (100 val maps) from the train-only networks: ours and Asaf's, blended.

    python scripts/make_kaggle.py OURS.pt ASAF.pt W_ASAF_415 W_ASAF_58 OUT.csv
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "submission"), str(ROOT)]
from lunar.data import Split  # noqa: E402
from predictor import BANDS, Predictor, augment, rt_channels, unaugment  # noqa: E402

ours, asaf, dst = sys.argv[1], sys.argv[2], sys.argv[5]
w = {"415": float(sys.argv[3]), "58": float(sys.argv[4])}
P = Predictor(json.load(open(ROOT / "data/metadata.json")), "mps", models=str(ROOT / ours), asaf=str(ROOT / asaf))
A, net = P.asaf, P.asaf.nets[0]
fs, dev = net["fs"], P.device
rows = [r.split(",")[0] for r in open(ROOT / "data/sample_submission.csv").read().splitlines()[1:]]
pix = defaultdict(list)
for n, r in enumerate(rows):
    band, terr, tx, i = r.split("_")
    pix[f"{terr}_{tx}"].append((n, BANDS.index(band[2:]), int(i)))
sp = Split("val", ROOT / "data")
row_of = {s: i for i, s in enumerate(sp.index.sample_id.astype(str))}
val, truth = np.zeros((3, len(rows))), np.zeros(len(rows))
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
        o = P.models["415"][0](torch.cat([augment([x], a, f, P.quad)[0] for a, f in P.views]))[:, :2].float()
        o = torch.stack([unaugment(o[j:j + 1], a, f)[0] for j, (a, f) in enumerate(P.views)]).mean(0)
        po = base + 10.0 * o.cpu().numpy()
        H, T = torch.tensor(hm, device=dev)[None], torch.tensor([[r.tx_row, r.tx_col]], dtype=torch.float32, device=dev)
        Z, G = torch.tensor([z], dtype=torch.float32, device=dev), torch.tensor([agl], dtype=torch.float32, device=dev)
        x, f = A.input_features(H, T, Z, net["formula_w"], A.hm_range, fs["names"], fs["bounce_cfg"], tx_agl=G,
                                tx_frame=fs["tx_frame"], rt_cfg=fs["rt_cfg"], rt=A._rt(H, T, Z, G, fs["rt_cfg"]))
        m = net["model"](torch.cat([A.d4_apply(x, j) for j in A.ks]), G.expand(8)).float()
        m = torch.stack([A.d4_invert(m[j], j) for j in A.ks]).mean(0)
        pa = torch.stack([A.output_to_db(m[A.BANDS.index(b)], f[b][0], A.pl_range, net["residual"]) for b in BANDS]).cpu().numpy()
        t = np.stack([np.asarray(sp.pl[b][i], np.float64) for b in BANDS])
        n, b, q = np.array(ps).T
        wa = np.array([w[c] for c in BANDS])[b]
        val[0, n], val[1, n] = po.reshape(2, -1)[b, q], pa.reshape(2, -1)[b, q]
        val[2, n] = (1 - wa) * val[0, n] + wa * val[1, n]
        truth[n] = t.reshape(2, -1)[b, q]
        if k % 20 == 19:
            print(f"{k + 1}/{len(pix)}  {time.time() - t0:.0f}s", flush=True)
assert np.isfinite(val).all() and (val > 0).all()
is4 = np.array([r.startswith("pl415") for r in rows])
for name, v in zip(("ours", "asaf", "blend"), val):
    e = (v - truth) ** 2
    print(f"{name:6s} 415 {e[is4].mean() ** .5:.4f}  5.8 {e[~is4].mean() ** .5:.4f}  pooled {e.mean() ** .5:.4f}")
with open(dst, "w") as fh:
    fh.write("ID,PL\n" + "\n".join(f"{r},{v:.4f}" for r, v in zip(rows, val[2])) + "\n")
print(f"{len(rows)} rows -> {dst}")
