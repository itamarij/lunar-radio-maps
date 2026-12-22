"""Checks for lunar.raytrace and lunar.physics_formula on small synthetic terrains (CPU).

Run with:  python tests/test_raytrace.py   (or pytest, if installed)
"""

import numpy as np
import torch

from lunar.data import load_metadata
from lunar import raytrace as rt
from lunar.physics_formula import GAINS, PhysicsFormula, powers

DEV = "cpu"
N = 64


def tables():
    return {b: rt.SlabTable(b, DEV) for b in ("415", "58")}


def test_material_matches_metadata():
    try:
        mat = load_metadata()["simulation"]["material"]
    except (FileNotFoundError, KeyError, RuntimeError):
        print("SKIP  metadata.json not available")
        return
    assert mat["relative_permittivity"] == rt.EPS_R
    assert mat["thickness_m"] == rt.THICKNESS_M
    assert mat["scattering_coefficient"] == rt.SCATTERING
    assert mat["conductivity_s_per_m"] == rt.SIGMA


def test_slab_energy_and_known_values():
    cos = np.linspace(0.01, 1, 200)
    for b in ("415", "58"):
        r_te, r_tm, t_te, t_tm = rt.slab_coefficients(cos, b)
        assert np.all(np.abs(r_te) ** 2 + np.abs(t_te) ** 2 <= 1 + 1e-9)    # lossy slab never adds energy
        assert np.all(np.abs(r_tm) ** 2 + np.abs(t_tm) ** 2 <= 1 + 1e-9)
    # head-on transmission: about 3.7 dB at 415 MHz, about 83 dB at 5.8 GHz
    t415 = -10 * np.log10(abs(rt.slab_coefficients(1.0, "415")[2]) ** 2)
    t58 = -10 * np.log10(abs(rt.slab_coefficients(1.0, "58")[2]) ** 2)
    assert 3.5 < t415 < 4.0 and 80 < t58 < 86


def test_flat_ground_is_free_space_and_fully_visible():
    hm = np.zeros((N, N), np.float32)
    m = rt.mechanisms(hm, (10, 20), 3.0, 3.0, device=DEV, block=8, tables=tables())
    assert m["n_cross"].max() == 0 and m["lit_frac"].min() == 1.0
    np.testing.assert_allclose(m["415"]["p_dir"], 1 / m["d3"] ** 2, rtol=1e-5)
    vis = rt.polar_visibility(torch.zeros(N, N), torch.tensor([[10.0, 20.0, 3.0]]), 1.0)
    assert float(vis.min()) > 0.99
    assert (m["415"]["p_scat"] > 0).all() and (m["58"]["p_spec"] > 0).all()


def test_wall_blocks_and_costs_two_crossings():
    hm = np.zeros((N, N), np.float32)
    hm[:, 30:34] = 20.0                         # a ridge across the map
    tab = tables()
    hm_t = torch.as_tensor(hm)
    _, _, gr, gc = rt.normals(hm_t)
    n_cross, loss = rt.crossing_loss(hm_t, (gr, gc), (32.0, 10.0, 2.0), tab)
    assert n_cross[32, 50] == 2 and n_cross[32, 20] == 0
    assert loss["415"][32, 50] > 2 * 3.5          # at least two head-on slab crossings
    assert loss["58"][32, 50] > 150
    vis = rt.polar_visibility(hm_t, torch.tensor([[32.0, 10.0, 2.0]]), 1.0)[0]
    assert vis[32, 50] < 0.01 and vis[32, 20] > 0.99
    m = rt.mechanisms(hm, (32, 10), 2.0, 2.0, device=DEV, block=8, subpixel=2, tables=tab)
    assert m["lit_frac"][32, 50] == 0.0 and m["lit_frac"][32, 20] == 1.0


def test_fast_crossing_matches_full():
    rng = np.random.default_rng(0)
    hm = np.cumsum(np.cumsum(rng.normal(size=(N, N)), 0), 1).astype(np.float32) * 0.05
    hm -= hm.min()
    hm_t = torch.as_tensor(hm)
    _, _, gr, gc = rt.normals(hm_t)
    tab = tables()
    a_n, a = rt.crossing_loss(hm_t, (gr, gc), (5.0, 5.0, float(hm[5, 5]) + 2), tab, max_cross=8)
    b_n, b = rt.crossing_loss(hm_t, (gr, gc), (5.0, 5.0, float(hm[5, 5]) + 2), tab, max_cross=500)
    few = a_n <= 8
    for k in a:
        assert float((a[k] - b[k])[few].abs().max()) < 1e-3


def test_unfitted_formula_is_pure_physics():
    hm = np.zeros((N, N), np.float32)
    hm[:, 40:44] = 15.0
    m = rt.mechanisms(hm, (20, 10), 3.0, 3.0, device=DEV, block=8, tables=tables())
    f = PhysicsFormula.unfitted()
    for b in ("415", "58"):
        np.testing.assert_allclose(f.predict(m, None, b), rt.pure_physics_db(m, b), atol=1e-3)
    assert powers(m["415"], m["d3"]).shape == (N, N, len(GAINS))


def test_tx_position_frames():
    assert rt.tx_position((10, 20), (256, 256)) == (10.0, 20.0)
    # scale256 pivots on the bottom-left corner (row 255, col 0): that corner stays put
    assert rt.tx_position((255, 0), (256, 256), "scale256") == (255.0, 0.0)
    r, c = rt.tx_position((0, 255), (256, 256), "scale256")
    assert abs(r - 255 / 256) < 1e-9 and abs(c - 255 * 255 / 256) < 1e-9
    assert rt.tx_position((5, 5), (256, 256), "pixel", (0.5, -0.5)) == (5.5, 4.5)


def test_gaussian_blur():
    flat = torch.full((32, 32), 3.0)
    assert torch.allclose(rt.gaussian_blur(flat, 0.6), flat)          # constant stays constant, edges too
    assert rt.gaussian_blur(flat, 0.0) is flat                        # sigma 0 is a no-op
    spot = torch.zeros(32, 32)
    spot[16, 16] = 1.0
    out = rt.gaussian_blur(spot, 0.5)
    assert abs(float(out.sum()) - 1.0) < 1e-5                         # power is conserved away from the edges
    assert float(out[16, 16]) < 1.0 and float(out[16, 17]) == float(out[17, 16]) > 0   # spread evenly


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\n{len(tests)} passed")
