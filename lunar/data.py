"""Read the lunar pathloss dataset from the flat .npy files in data/.

Arrays are memory-mapped, so opening a split is instant and each sample is
read from disk only when asked for.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

GRID = 256                                      # every map is 256 x 256 pixels, 1 m each
BANDS = ("415", "58")
BAND_NAME = {"415": "415 MHz", "58": "5.8 GHz"}


def result_json(obj):
    """obj as JSON text for a file under results/, with paths inside the repo written relative to it."""
    return json.dumps(obj, indent=2, default=str).replace(f"{REPO_ROOT}/", "") + "\n"


def default_device():
    """cuda if there is an NVIDIA GPU (Hyak), else mps (Apple GPU), else cpu."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_metadata(data_dir=DATA_DIR):
    meta = json.loads((Path(data_dir) / "metadata.json").read_text())
    # The original Kaggle metadata said the TX was a fixed 3 m above the ground.
    # That was wrong; the corrected file (Dec 2026) sets this field to null and the
    # real heights live in <split>_tx_heights.csv. Refuse the old file.
    if meta["simulation"].get("tx_height_m_agl") is not None:
        raise ValueError(
            f"{data_dir}/metadata.json is the pre-correction version "
            f"(tx_height_m_agl = {meta['simulation']['tx_height_m_agl']}). "
            "Download the corrected metadata.json from Kaggle.")
    return meta


class Split:
    """One split (train or val) of the dataset."""

    def __init__(self, name, data_dir=DATA_DIR):
        d = Path(data_dir)
        self.name = name
        self.index = pd.read_csv(d / f"{name}_index.csv", dtype={"sample_id": str})
        # Per-sample antenna heights, added by the organizers in Dec 2026.
        self.tx_heights = pd.read_csv(d / f"{name}_tx_heights.csv", dtype={"sample_id": str})
        if not (self.index.sample_id.values == self.tx_heights.sample_id.values).all():
            raise ValueError(f"{name}: tx_heights rows are not in index order")
        self.hm = np.load(d / f"{name}_hm.npy", mmap_mode="r")
        self.pl = {b: np.load(d / f"{name}_pl{b}.npy", mmap_mode="r") for b in BANDS}
        self.mask = {b: np.load(d / f"{name}_mask{b}.npy", mmap_mode="r") for b in BANDS}

    def __len__(self):
        return len(self.index)

    def sample(self, i):
        """Everything for sample i, as plain float32 / bool arrays."""
        row = self.index.iloc[i]
        return {
            "i": i,
            "id": row.sample_id,
            "terrain": int(row.terrain_id),
            "group": row.group,
            "tx": (int(row.tx_row), int(row.tx_col)),
            "tx_z": float(self.tx_heights.tx_z_m.iloc[i]),      # antenna height, heightmap frame (m)
            "tx_agl": float(self.tx_heights.tx_agl_m.iloc[i]),  # antenna height above the ground (m)
            "hm": np.asarray(self.hm[row.hm_row], dtype=np.float32),
            "pl": {b: np.asarray(self.pl[b][i], dtype=np.float32) for b in BANDS},
            # Masks are bit-packed, 8 pixels per byte. True = ray-traced (scored) pixel.
            "mask": {b: np.unpackbits(np.asarray(self.mask[b][i])).reshape(GRID, GRID).astype(bool)
                     for b in BANDS},
        }
