"""Average the maps of an earlier package with Asaf's rerun test maps (scripts/rerun_asaf.py test).

    python scripts/merge_maps.py EARLIER_predictions.zip SHARE415 SHARE58 OUT_predictions.zip

new map = (1 - share) * earlier map + share * rerun map. Writes float16 .npy files, as run_submission.py does.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
src, share, dst = sys.argv[1], {"415": float(sys.argv[2]), "58": float(sys.argv[3])}, sys.argv[4]
ids = pd.read_csv(ROOT / "data/test_index.csv", dtype={"sample_id": str}).sample_id.values
new = np.load(ROOT / "outputs/asaf_fixed_test/new.npy", mmap_mode="r")
assert new.shape == (len(ids), 2, 256, 256), new.shape
sq = n = 0
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zo:
    assert len([x for x in zi.namelist() if x.endswith(".npy")]) == 2 * len(ids)
    for i, s in enumerate(ids):
        for j, b in enumerate(("415", "58")):
            f = f"predictions/pl{b}_{s}.npy"
            a, c = np.load(io.BytesIO(zi.read(f))).astype(np.float32), np.asarray(new[i, j])
            assert a.shape == (256, 256) and np.isfinite(a).all() and np.isfinite(c).all() and c.min() > 0, f
            m = (1 - share[b]) * a + share[b] * c
            sq += float(((m - a) ** 2).mean()); n += 1
            buf = io.BytesIO(); np.save(buf, m.astype(np.float16)); zo.writestr(f, buf.getvalue())
print(f"{n} maps written to {dst}; RMS change from the earlier maps {(sq / n) ** 0.5:.3f} dB")
