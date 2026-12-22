"""Pathloss from the ray-tracing mechanisms in raytrace.py, with a few fitted constants.

Per band:
    PL = 20*log10(4*pi/lambda) - 10*log10( sum_k g_k * power_k )  [+ X @ w]

powers: p_dir, p_scat, p_scat2, p_thru, p_spec from raytrace.mechanisms, and 1/d^2 as a floor for
paths the model leaves out (more bounces, mirror reflections into shadow). The gains g_k are fitted
(exp of a free parameter, so they stay positive). Unfitted physics is g = 1 for dir, scat, scat2,
spec and g = 0 for thru and floor. X are the old LOS formula terms, as optional
dB corrections. Fitting minimizes squared error in dB, the competition metric, with L-BFGS.
"""

import json
from pathlib import Path

import numpy as np
import torch

from .data import BANDS
from .formula import TERMS, design_matrix
from .raytrace import pl_offset_db

GAINS = ("dir", "scat", "scat2", "thru", "spec", "floor")
POWER_KEYS = ("p_dir", "p_scat", "p_scat2", "p_thru", "p_spec")
UNFITTED = {"dir": 0.0, "scat": 0.0, "scat2": 0.0, "thru": -np.inf, "spec": 0.0, "floor": -np.inf}
INIT = {"dir": 0.0, "scat": 0.0, "scat2": 0.0, "thru": -3.0, "spec": 0.0, "floor": -11.5}


def powers(mech_band, d3):
    """Stack the power columns (..., len(GAINS)) from one band's mechanism dict."""
    return np.stack([mech_band[k] for k in POWER_KEYS] + [1.0 / np.maximum(d3, 0.5) ** 2], -1)


class PhysicsFormula:
    def __init__(self, log_gains, w=None, info=None):
        """log_gains[band]: natural-log gains in GAINS order. w[band]: weights on TERMS or None."""
        self.log_gains = {b: np.asarray(log_gains[b], np.float64) for b in BANDS}
        self.w = None if w is None else {b: np.asarray(w[b], np.float64) for b in BANDS}
        self.info = info or {}

    @classmethod
    def unfitted(cls):
        return cls({b: [UNFITTED[g] for g in GAINS] for b in BANDS})

    def predict_flat(self, P, X, band):
        """P (N, len(GAINS)) powers, X (N, len(TERMS)) or None. Returns PL in dB."""
        g = np.exp(self.log_gains[band])
        pl = pl_offset_db(band) - 10 * np.log10(np.maximum(P @ g, 1e-30))
        if self.w is not None:
            pl = pl + X @ self.w[band]
        return pl

    def predict(self, mech, los_feat, band):
        """Full map (H, W) from mechanisms() output and los_features() output."""
        P = powers(mech[band], mech["d3"]).reshape(-1, len(GAINS))
        X = None
        if self.w is not None:
            X = design_matrix({k: v.ravel() for k, v in los_feat.items()}, mech["d3"].ravel())
        return self.predict_flat(P, X, band).reshape(mech["d3"].shape).astype(np.float32)

    @classmethod
    def fit(cls, rows, use_terms, fit_gains=GAINS, iters=300, info=None):
        """rows[band] = (P (N, len(GAINS)), X (N, T), y (N,)) training pixels. Gains not in fit_gains
        keep their unfitted value. Returns the fitted formula; prints the final train RMSE per band."""
        log_gains, ws = {}, {}
        for b in BANDS:
            P, X, y = (torch.as_tensor(np.asarray(a, np.float64)) for a in rows[b])
            free = torch.tensor([g in fit_gains for g in GAINS])
            init = torch.tensor([INIT[g] if g in fit_gains else UNFITTED[g] for g in GAINS], dtype=torch.float64)
            theta = torch.zeros(len(GAINS), dtype=torch.float64, requires_grad=True)
            w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=use_terms)
            params = [theta] + ([w] if use_terms else [])
            opt = torch.optim.LBFGS(params, lr=1, max_iter=iters, line_search_fn="strong_wolfe")
            c0 = pl_offset_db(b)

            def pred():
                lg = torch.where(free, init + theta, init)
                pl = c0 - 10 * torch.log10((P * torch.exp(lg)).sum(-1).clamp_min(1e-30))
                return pl + (X @ w if use_terms else 0)

            def closure():
                opt.zero_grad()
                loss = ((pred() - y) ** 2).mean()
                loss.backward()
                return loss

            opt.step(closure)
            with torch.no_grad():
                rmse = float(((pred() - y) ** 2).mean().sqrt())
                log_gains[b] = torch.where(free, init + theta, init).numpy()
                ws[b] = w.detach().numpy()
            print(f"  band {b}: train rmse {rmse:.3f}  gains {np.exp(log_gains[b]).round(4).tolist()}")
        return cls(log_gains, ws if use_terms else None, info)

    def save(self, path):
        data = {"model": "physics_formula", "gains": list(GAINS), "terms": list(TERMS) if self.w else None,
                "log_gains": {b: self.log_gains[b].tolist() for b in BANDS},
                "w": None if self.w is None else {b: self.w[b].tolist() for b in BANDS}, "info": self.info}
        Path(path).write_text(json.dumps(data, indent=2, default=float) + "\n")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["log_gains"], d["w"], d.get("info"))
