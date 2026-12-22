"""Python side of replica/rt.c: a Monte Carlo copy of the organizers' Sionna RT 1.1.0 radio-map run.

Geometry (checked against the tx_agl_m column, 2 mm median error on 400 val samples):
  * mesh vertex (i, j) of the un-flipped heightmap A = hm[::-1] sits at x = j*s, y = i*s, s = 256/255 m
  * the TX sits at x = tx_col m, y = (255 - tx_row) m, z = tx_z_m
  * labels: per-triangle values of the +1 m measurement mesh, interpolated linearly from triangle
    centroids onto linspace(min centroid, max centroid, 256) in x and y, then flipped up-down
"""

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIB = HERE / "librt.so"
C0 = 299_792_458.0
EPS0 = 8.8541878128e-12
FREQ = {"415": 415e6, "58": 5.775e9}
SIGMA = {"415": 0.0003562, "58": 0.009324}
EPS_R, THICK, S_COEF, KX = 3.411, 10.0, 0.632, 0.1
N_SIONNA = 4_000_000_000
RAY_EPS = 1500 * 2.0 ** -24      # Mitsuba 3 math::RayEpsilon<float>
NCAT = 8
CAT_NAMES = {0: "los", 1: "spec", 2: "diff", 3: "diff+spec", 4: "refr", 5: "refr+spec", 6: "refr+diff", 7: "all3"}


class Params(ctypes.Structure):
    _fields_ = [("H", ctypes.c_int), ("W", ctypes.c_int), ("s", ctypes.c_double),
                ("z", ctypes.POINTER(ctypes.c_float)), ("diag", ctypes.c_int), ("meas_dz", ctypes.c_double),
                ("tx", ctypes.c_double * 3), ("lam", ctypes.c_double), ("eta_re", ctypes.c_double),
                ("eta_im", ctypes.c_double), ("thick", ctypes.c_double), ("S", ctypes.c_double),
                ("kx", ctypes.c_double), ("max_depth", ctypes.c_int), ("spec_on", ctypes.c_int),
                ("diff_on", ctypes.c_int), ("refr_on", ctypes.c_int), ("n_lattice", ctypes.c_uint64),
                ("r0", ctypes.c_uint64), ("r1", ctypes.c_uint64), ("seed", ctypes.c_uint64),
                ("nthreads", ctypes.c_int), ("off_abs", ctypes.c_double), ("off_rel", ctypes.c_double),
                ("fx", ctypes.c_double), ("fy", ctypes.c_double), ("fz", ctypes.c_double)]


def _lib():
    src = HERE / "rt.c"
    if not LIB.exists() or LIB.stat().st_mtime < src.stat().st_mtime:
        flags = ["-O3", "-shared", "-fPIC"] + ([] if os.uname().sysname == "Darwin" else ["-fopenmp"])
        subprocess.run(["cc", *flags, "-o", str(LIB), str(src), "-lm"], check=True)
    lib = ctypes.CDLL(str(LIB))
    lib.rt_trace.argtypes = [ctypes.POINTER(Params), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint32)]
    lib.rt_los.argtypes = [ctypes.POINTER(Params), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    return lib


class Scene:
    """One sample's mesh and TX in the simulator frame."""

    def __init__(self, hm, tx_row, tx_col, tx_z, diag=0):
        self.A = np.ascontiguousarray(np.asarray(hm, dtype=np.float32)[::-1])
        self.H, self.W = self.A.shape
        self.s = 256.0 / 255.0
        self.tx = (float(tx_col), float(self.H - 1 - tx_row), float(tx_z))
        self.diag = diag
        self.ntri = 2 * (self.H - 1) * (self.W - 1)

    def params(self, band, n_lattice=N_SIONNA, r0=0, r1=0, seed=0, max_depth=100, nthreads=None,
               spec=True, diff=True, refr=True, off_abs=2e-5, off_rel=0.0, frame=(0.0, 0.0, 0.0)):
        f = FREQ[band]
        p = Params()
        p.H, p.W, p.s = self.H, self.W, self.s
        p.z = self.A.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        p.diag, p.meas_dz = self.diag, 1.0
        p.tx[:] = self.tx
        p.lam = C0 / f
        p.eta_re, p.eta_im = EPS_R, -SIGMA[band] / (2 * np.pi * f * EPS0)
        p.thick, p.S, p.kx, p.max_depth = THICK, S_COEF, KX, max_depth
        p.spec_on, p.diff_on, p.refr_on = int(spec), int(diff), int(refr)
        p.n_lattice, p.r0, p.r1, p.seed = n_lattice, r0, r1, seed
        p.nthreads = nthreads or os.cpu_count()
        p.off_abs, p.off_rel = off_abs, off_rel
        p.fx, p.fy, p.fz = frame
        return p

    def trace(self, band, n_lattice, rays=None, seed=0, **kw):
        """Monte Carlo over lattice rays (all n_lattice by default, or an evenly spread subset of
        `rays` of them). Returns (path gain per category, shape (8, ntri), hits per triangle)."""
        lib = _lib()
        acc = np.zeros(NCAT * self.ntri)
        hits = np.zeros(self.ntri, dtype=np.uint32)
        p = self.params(band, n_lattice=n_lattice, r0=0, r1=n_lattice, seed=seed, **kw)
        lib.rt_trace(ctypes.byref(p), acc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                     hits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
        lam = C0 / FREQ[band]
        return acc.reshape(NCAT, self.ntri) * (lam / (4 * np.pi)) ** 2, hits

    def los(self, band, q=4):
        """Expected line-of-sight path gain per triangle (N -> infinity)."""
        lib = _lib()
        out = np.zeros(self.ntri)
        p = self.params(band)
        lib.rt_los(ctypes.byref(p), q, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        lam = C0 / FREQ[band]
        return out * (lam / (4 * np.pi)) ** 2

    def centroids(self):
        """(x, y) of every triangle centroid, in triangle order."""
        H, W, s = self.H, self.W, self.s
        i, j = np.meshgrid(np.arange(H - 1), np.arange(W - 1), indexing="ij")
        i, j = i.ravel().astype(float), j.ravel().astype(float)
        if self.diag == 0:   # (v00, v01, v11) and (v00, v10, v11)
            c0 = (j + 2 / 3, i + 1 / 3)
            c1 = (j + 1 / 3, i + 2 / 3)
        else:                # (v00, v01, v10) and (v01, v11, v10)
            c0 = (j + 1 / 3, i + 1 / 3)
            c1 = (j + 2 / 3, i + 2 / 3)
        x = np.stack([c0[0], c1[0]], 1).ravel() * s
        y = np.stack([c0[1], c1[1]], 1).ravel() * s
        return x, y

    def to_grid(self, tri_values):
        """Per-triangle values -> the 256 x 256 label grid (stored orientation), griddata-linear style."""
        import matplotlib.tri as mtri
        x, y = self.centroids()
        if not hasattr(self, "_interp_tri"):
            self._interp_tri = mtri.Triangulation(x, y)
        g = np.linspace(x.min(), x.max(), self.W)
        gy = np.linspace(y.min(), y.max(), self.H)
        X, Y = np.meshgrid(g, gy)
        vals = np.asarray(tri_values, dtype=float)
        z = mtri.LinearTriInterpolator(self._interp_tri, np.nan_to_num(vals, nan=0.0))(X, Y)
        out = np.asarray(z.filled(np.nan), dtype=float)
        bad = ~np.isfinite(vals)
        if bad.any():   # a pixel is missing if any of its donor centroids is missing, as griddata with NaNs
            zb = mtri.LinearTriInterpolator(self._interp_tri, bad.astype(float))(X, Y)
            out[np.asarray(zb.filled(1.0)) > 1e-9] = np.nan
        return out[::-1]


def gain_to_db(g):
    with np.errstate(divide="ignore"):
        return np.where(g > 0, -10 * np.log10(np.maximum(g, 1e-300)), np.nan)
