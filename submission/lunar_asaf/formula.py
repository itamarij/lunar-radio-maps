"""FSPL + line-of-sight formula: a pathloss predictor with no neural network.

For each pixel and band:

    PL = FSPL(d, f)
       + if line of sight:  a + b*log(1 + clearance) + c*log10(d)
       + if blocked:        k + alpha*log(1 + meters blocked)
                              + beta2*[2 bumps] + beta3*[3+ bumps]
                              + gamma*log(1 + deepest point) + delta*log(1 + last bump -> RX)
                              + eps*log(1 + TX -> first bump) + zeta*log10(d)

The weights are fit per band by least squares on train pixels. Why these terms:
at 415 MHz Sionna's 10 m regolith slab charges a fixed loss per surface crossing,
so the bump count matters and the length barely does; at 5.8 GHz the ground is
opaque, so how deep into the shadow a pixel sits matters instead. The bump count
gets separate terms for 2 and 3+ bumps because the toll levels off: once the
signal through the ground is gone, scattering from elsewhere takes over, and a
linear per-bump toll overshot by 12-49 dB at 4+ bumps.
"""

import json
from pathlib import Path

import numpy as np

from .data import BANDS
from .physics import FREQ_HZ, distance_3d, fspl_db, los_features

TERMS = (
    "lit", "lit*log1p(clearance)", "lit*log10(d)",
    "blocked", "blocked*log1p(blocked_m)", "blocked*[n_bumps==2]", "blocked*[n_bumps>=3]",
    "blocked*log1p(max_depth)", "blocked*log1p(d_last_rx)", "blocked*log1p(d_tx_first)",
    "blocked*log10(d)",
)


def design_matrix(feat, d3):
    """One row per pixel, one column per term in TERMS. Inputs are flat arrays."""
    f = {k: np.asarray(v, dtype=np.float64) for k, v in feat.items()}
    blocked = (f["n_bumps"] > 0).astype(np.float64)
    lit = 1.0 - blocked
    logd = np.log10(np.maximum(np.asarray(d3, dtype=np.float64), 1.0))
    cols = [
        lit,
        lit * np.log1p(np.maximum(-f["max_depth"], 0.0)),
        lit * logd,
        blocked,
        blocked * np.log1p(f["blocked_m"]),
        blocked * (f["n_bumps"] == 2),
        blocked * (f["n_bumps"] >= 3),
        blocked * np.log1p(np.maximum(f["max_depth"], 0.0)),
        blocked * np.log1p(f["d_last_rx"]),
        blocked * np.log1p(f["d_tx_first"]),
        blocked * logd,
    ]
    return np.stack(cols, axis=-1)


class LosFormula:
    """Fitted weights per band, plus the code to apply them to a map."""

    def __init__(self, weights, info=None):
        self.weights = {b: np.asarray(weights[b], dtype=np.float64) for b in BANDS}
        self.info = info or {}

    @classmethod
    def fit(cls, rows, info=None):
        """rows[band] = (feature dict of flat arrays, flat d3, flat residual PL - FSPL)."""
        weights = {}
        for b in BANDS:
            feat, d3, residual = rows[b]
            X = design_matrix(feat, d3)
            weights[b] = np.linalg.lstsq(X, np.asarray(residual, dtype=np.float64), rcond=None)[0]
        return cls(weights, info)

    def extra_db(self, feat, d3, band):
        """Loss on top of FSPL for flat feature arrays."""
        return design_matrix(feat, d3) @ self.weights[band]

    def predict(self, hm, tx, tx_z, device="cpu", bands=BANDS, feat=None):
        """Full (H, W) pathloss maps in dB, one per band. LOS is computed once."""
        if feat is None:
            feat = los_features(hm, tx, tx_z, device=device)
        d3 = distance_3d(hm, tx, tx_z)
        flat = {k: v.ravel() for k, v in feat.items()}
        X = design_matrix(flat, d3.ravel())
        return {b: (fspl_db(d3, FREQ_HZ[b]) + (X @ self.weights[b]).reshape(d3.shape)).astype(np.float32)
                for b in bands}

    def save(self, path):
        data = {"model": "los_formula", "terms": list(TERMS),
                "weights": {b: self.weights[b].tolist() for b in BANDS}, "info": self.info}
        Path(path).write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data.get("terms") != list(TERMS):
            raise ValueError(f"{path} was fit with different terms than this code uses")
        return cls(data["weights"], data.get("info"))
