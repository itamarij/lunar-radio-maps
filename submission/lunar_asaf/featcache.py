"""On-disk caches of expensive input features (written by scripts/cache_features.py).

Per split, in the cache directory:
    <split>.npy            (N, C, 256, 256) float16, raw values in the kind's key order
    <split>_done.npy       (N,) bool, which samples are written
    <split>_cfg.json       meta(): kind, keys, settings and which samples; must match to be used
    <split>.complete       written once every sample is done
"""

import json
from pathlib import Path

import numpy as np

from .bounce import BOUNCE_KEYS
from .rtfeat import RT_KEYS

KINDS = {"bounce": BOUNCE_KEYS, "raytrace": RT_KEYS}


def meta(kind, cfg, split):
    """What a cache records about itself. split is a lunar.data.Split."""
    m = {"keys": list(KINDS[kind]), f"{kind}_cfg": dict(cfg), "n": len(split),
         "first_id": str(split.index.sample_id.iloc[0]), "last_id": str(split.index.sample_id.iloc[-1])}
    return json.loads(json.dumps(m))            # normalized the way it is stored (tuples -> lists)


def open_for_reading(cache_dir, kind, name, cfg, split):
    """Read-only memmap of one split's cache. Raises ValueError when it is missing, unfinished or
    was made with other settings or data."""
    d = Path(cache_dir)
    if not (d / f"{name}.complete").exists():
        raise ValueError(f"{d}/{name}.complete missing: run scripts/cache_features.py --kind {kind} "
                         f"for split '{name}' to the end")
    have = json.loads((d / f"{name}_cfg.json").read_text())
    want = meta(kind, cfg, split)
    if have != want:
        raise ValueError(f"{d}/{name}_cfg.json does not match this run:\n  {have}\nvs\n  {want}")
    return np.load(d / f"{name}.npy", mmap_mode="r")


def open_for_writing(cache_dir, kind, name, cfg, split, create):
    """(features memmap, done memmap), creating the files when create=True and they are missing."""
    d = Path(cache_dir)
    m = meta(kind, cfg, split)
    cfg_path = d / f"{name}_cfg.json"
    if cfg_path.exists():
        have = json.loads(cfg_path.read_text())
        if have != m:
            raise ValueError(f"{cfg_path} was made with different settings or data:\n  {have}\nvs\n  {m}")
    elif create:
        d.mkdir(parents=True, exist_ok=True)
        np.lib.format.open_memmap(d / f"{name}.npy", mode="w+", dtype=np.float16,
                                  shape=(len(split), len(KINDS[kind]), 256, 256)).flush()
        np.lib.format.open_memmap(d / f"{name}_done.npy", mode="w+", dtype=np.bool_, shape=(len(split),)).flush()
        cfg_path.write_text(json.dumps(m, indent=2) + "\n")
    return np.load(d / f"{name}.npy", mmap_mode="r+"), np.load(d / f"{name}_done.npy", mmap_mode="r+")
