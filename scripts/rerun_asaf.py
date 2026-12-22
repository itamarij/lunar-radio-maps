"""Rerun Asaf's network with the slab_db fix (see AsafNets._rt in submission/predictor.py), once per sample.

    python scripts/rerun_asaf.py test    # outputs/asaf_fixed_test/new.npy, float32 (N, 2, 256, 256)
    python scripts/rerun_asaf.py val     # outputs/asaf_fixed_val/predictions/, as run_submission.py writes them

scripts/merge_maps.py then averages the test maps with the ones of an earlier package. Interrupted runs continue.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "submission"), str(ROOT)]
from predictor import BANDS, Predictor  # noqa: E402

split = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
out = ROOT / "outputs" / f"asaf_fixed_{split}"
idx = pd.read_csv(ROOT / f"data/{split}_index.csv", dtype={"sample_id": str}).iloc[:limit]
h = pd.read_csv(ROOT / f"data/{split}_tx_heights.csv", dtype={"sample_id": str}).iloc[:limit]
assert (idx.sample_id.values == h.sample_id.values).all()
hms = np.load(ROOT / f"data/{split}_hm.npy", mmap_mode="r")
A = Predictor(json.load(open(ROOT / "data/metadata.json")), "mps", models="none",
              asaf=str(ROOT / "asaf_release_dl/cnn_K2_LAP.pt")).asaf
net, dev = A.nets[0], A.device
fs, scale = net["fs"], None
from lunar_asaf.features import FORMULA_SCALE  # noqa: E402
slab = {b: list(fs["names"]).index(f"rt_slab_db_{b}") for b in A.BANDS}
n = len(idx)
if split == "test":
    shape = (n, 2, 256, 256)
    mode = "r+" if (out / "new.npy").exists() and np.load(out / "new.npy", mmap_mode="r").shape == shape else "w+"
    maps = {k: np.lib.format.open_memmap(out / f"{k}.npy", mode, np.float32, shape) for k in ("new",)}
    done = {i for i in range(n) if maps["new"][i, 1, 0, 0] != 0}
else:
    done = {i for i in range(n) if (out / f"predictions/pl58_{idx.sample_id.iloc[i]}.npy").exists()}
t0, k = time.time(), 0
with torch.no_grad():
    for i in range(n):
        if i in done:
            continue
        r = idx.iloc[i]
        hm = torch.tensor(np.asarray(hms[int(r.hm_row)], np.float32), device=dev)[None]
        tx = torch.tensor([[r.tx_row, r.tx_col]], dtype=torch.float32, device=dev)
        z = torch.tensor([h.tx_z_m.iloc[i]], dtype=torch.float32, device=dev)
        agl = torch.tensor([h.tx_agl_m.iloc[i]], dtype=torch.float32, device=dev)
        rt = A.rtfeat.raytrace_features(hm, tx, z, agl, fs["rt_cfg"])
        x, formula = A.input_features(hm, tx, z, net["formula_w"], A.hm_range, fs["names"], fs["bounce_cfg"],
                                      tx_agl=agl, tx_frame=fs["tx_frame"], rt_cfg=fs["rt_cfg"], rt=rt)
        fixed = A._rt(hm, tx, z, agl, fs["rt_cfg"], rt=rt.clone())
        xn = x.clone()
        for b, c in slab.items():
            xn[:, c] = fixed[:, A.rtfeat.RT_KEYS.index(f"slab_db_{b}")] / FORMULA_SCALE
        xs = {"new": xn}
        o = net["model"](torch.cat([A.d4_apply(v, j) for v in xs.values() for j in A.ks]), agl.expand(8 * len(xs))).float()
        for g, name in enumerate(xs):
            m = torch.stack([A.d4_invert(o[8 * g + j], j) for j in A.ks]).mean(0)
            p = torch.stack([A.output_to_db(m[A.BANDS.index(b)], formula[b][0], A.pl_range, net["residual"])
                             for b in BANDS]).clamp(*A.pl_range).cpu().numpy()
            if split == "test":
                maps[name][i] = p
            else:
                for j, b in enumerate(BANDS):
                    np.save(out / f"predictions/pl{b}_{r.sample_id}.npy", p[j].astype(np.float16))
        k += 1
        if k % 100 == 0 or k == 20:
            print(f"{split} {i + 1}/{n}  {1e3 * (time.time() - t0) / k:.0f} ms per sample", flush=True)
print(f"{split} done: {n} samples", flush=True)
