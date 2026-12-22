"""Checks for lunar.physics and lunar.formula on terrains with known answers.

Run with:  python tests/test_physics.py   (or pytest, if installed)
"""

import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from lunar.formula import TERMS, LosFormula, design_matrix
from lunar.physics import distance_3d, fspl_db, los_features

N = 256
TX, TX_Z = (128, 100), 2.5


def ridges(*col_ranges, height=20.0):
    hm = np.zeros((N, N), np.float32)
    for c0, c1 in col_ranges:
        hm[:, c0:c1 + 1] = height
    return hm


def test_fspl_constant():
    # -147.55 is 20*log10(4*pi/c)
    exact = 20 * math.log10(4 * math.pi / 299_792_458.0)
    assert abs(exact - (-147.55)) < 0.01
    # doubling distance adds 6.02 dB
    assert abs(fspl_db(200.0, 415e6) - fspl_db(100.0, 415e6) - 6.0206) < 1e-3


def test_flat_terrain_is_all_line_of_sight():
    hm = np.zeros((N, N), np.float32)
    f = los_features(hm, TX, TX_Z)
    assert f["n_bumps"].max() == 0 and f["blocked_m"].max() == 0
    assert f["max_depth"].max() < 0, "flat ground should always leave clearance"
    assert f["d_tx_first"].max() == 0 and f["d_last_rx"].max() == 0


def test_single_ridge():
    hm = ridges((140, 144))                       # 5 m wide, 20 m tall wall across the map
    f = los_features(hm, TX, TX_Z)
    # straight along the TX row, receiver well behind the ridge
    r, c = 128, 220
    assert f["n_bumps"][r, c] == 1
    assert 4.0 <= f["blocked_m"][r, c] <= 6.5, f["blocked_m"][r, c]
    assert 38.0 <= f["d_tx_first"][r, c] <= 41.5, f["d_tx_first"][r, c]       # 140 - 100
    assert 74.0 <= f["d_last_rx"][r, c] <= 77.5, f["d_last_rx"][r, c]        # 220 - 144
    assert f["max_depth"][r, c] > 15
    # everything on the TX side of the ridge is clear
    assert f["n_bumps"][:, :139].max() == 0


def test_two_ridges_count_as_two_bumps():
    hm = ridges((140, 144), (170, 174))
    f = los_features(hm, TX, TX_Z)
    r, c = 128, 220
    assert f["n_bumps"][r, c] == 2
    assert 8.0 <= f["blocked_m"][r, c] <= 12.5, f["blocked_m"][r, c]
    # between the ridges: one bump
    assert f["n_bumps"][128, 160] == 1


def test_rotation_equivariance():
    rng = np.random.default_rng(0)
    hm = rng.normal(size=(N, N)).astype(np.float32)
    for _ in range(4):                              # smooth it into hills
        hm = (hm + np.roll(hm, 1, 0) + np.roll(hm, -1, 0) + np.roll(hm, 1, 1) + np.roll(hm, -1, 1)) / 5
    hm = hm * 40
    tx = (90, 150)
    tx_z = float(hm[tx]) + 2.5
    f = los_features(hm, tx, tx_z)
    # np.rot90 moves (r, c) to (N-1-c, r)
    g = los_features(np.rot90(hm).copy(), (N - 1 - tx[1], tx[0]), tx_z)
    for k in f:
        a, b = np.rot90(f[k]), g[k]
        mism = np.mean(np.abs(a - b) > 1e-3)
        assert mism < 0.001, f"{k}: {mism:.4%} of pixels differ after rotation"


def test_cpu_and_gpu_agree():
    if not torch.backends.mps.is_available():
        return
    hm = ridges((140, 144), (170, 174)) + np.linspace(0, 5, N, dtype=np.float32)[None, :]
    a = los_features(hm, TX, TX_Z, device="cpu")
    b = los_features(hm, TX, TX_Z, device="mps")
    for k in a:
        assert np.mean(np.abs(a[k] - b[k]) > 1e-3) < 0.001, k


def test_distance_never_zero_at_tx():
    hm = np.zeros((N, N), np.float32)
    d = distance_3d(hm, TX, TX_Z)
    assert d.min() > 1.0          # antenna 2.5 m up, receiver 1 m up -> 1.5 m apart


def test_fit_recovers_known_weights():
    rng = np.random.default_rng(1)
    n = 50_000
    feat = {"blocked_m": rng.exponential(10, n) * (rng.random(n) < 0.4),
            "max_depth": rng.normal(0, 5, n), "d_tx_first": rng.uniform(0, 100, n),
            "d_last_rx": rng.uniform(0, 100, n)}
    feat["n_bumps"] = np.where(feat["blocked_m"] > 0, rng.integers(1, 6, n), 0).astype(float)
    d3 = rng.uniform(2, 300, n)
    X = design_matrix(feat, d3)
    w_true = rng.normal(0, 5, len(TERMS))
    y = X @ w_true + rng.normal(0, 0.1, n)
    rows = {b: (feat, d3, y) for b in ("415", "58")}
    model = LosFormula.fit(rows)
    assert np.allclose(model.weights["415"], w_true, atol=0.05), model.weights["415"] - w_true


def test_save_load_roundtrip():
    w = {"415": np.arange(len(TERMS), dtype=float), "58": -np.arange(len(TERMS), dtype=float)}
    m = LosFormula(w, {"note": "test"})
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "w.json"
        m.save(p)
        m2 = LosFormula.load(p)
    for b in w:
        assert np.array_equal(m2.weights[b], w[b])


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\n{len(tests)} passed")
