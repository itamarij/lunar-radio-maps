"""Masked RMSE scoring, computed two ways that must agree.

  official  lunar.official.metrics.MetricAccumulator, fed exactly like the
            organizers' score_submission.py: (x - lo) / (hi - lo), not clipped
  direct    sqrt(mean((pred - target)^2)) over valid pixels, in dB, float64

Combined score = plain mean of the two per-band masked RMSEs (50/50).
"""

import numpy as np
import torch

from .data import BANDS
from .official.metrics import MetricAccumulator


class Scorer:
    def __init__(self, meta, batch=32):
        self.lo, hi = meta["pathloss_range_db"]
        self.scale = float(hi - self.lo)
        self.batch = batch
        self.official = {b: MetricAccumulator(self.scale) for b in BANDS}
        self.sq_err = {b: 0.0 for b in BANDS}
        self.err_sum = {b: 0.0 for b in BANDS}
        self.n_valid = {b: 0 for b in BANDS}
        self.per_map = {b: [] for b in BANDS}
        self._pending = {b: ([], [], []) for b in BANDS}

    def update(self, band, pred, target, mask):
        """One (H, W) map: prediction and target in dB, mask True = scored pixel."""
        err = pred[mask].astype(np.float64) - target[mask]
        self.sq_err[band] += float((err ** 2).sum())
        self.err_sum[band] += float(err.sum())
        self.n_valid[band] += err.size
        self.per_map[band].append(float(np.sqrt((err ** 2).mean())) if err.size else float("nan"))
        p = self._pending[band]
        p[0].append(np.asarray(pred, np.float32)); p[1].append(np.asarray(target, np.float32)); p[2].append(mask)
        if len(p[0]) >= self.batch:
            self._flush(band)

    def _flush(self, band):
        preds, targets, masks = self._pending[band]
        if not preds:
            return
        pn = (torch.from_numpy(np.stack(preds)) - self.lo) / self.scale
        tn = (torch.from_numpy(np.stack(targets)) - self.lo) / self.scale
        self.official[band].update(pn[:, None], tn[:, None], torch.from_numpy(np.stack(masks))[:, None])
        for lst in self._pending[band]:
            lst.clear()

    def results(self, tol_db=1e-3):
        out = {"per_band": {}}
        for b in BANDS:
            self._flush(b)
            off = self.official[b].compute()["rmse_db_masked"]
            direct = (self.sq_err[b] / self.n_valid[b]) ** 0.5
            if abs(off - direct) > tol_db:
                raise AssertionError(f"band {b}: official {off} vs direct {direct} disagree")
            maps = np.array(self.per_map[b])
            out["per_band"][b] = {
                "rmse_db_masked": off, "rmse_db_masked_direct": direct,
                "bias_db": self.err_sum[b] / self.n_valid[b],
                "per_map_rmse_median": float(np.nanmedian(maps)),
                "per_map_rmse_worst": float(np.nanmax(maps)),
                "worst_map_index": int(np.nanargmax(maps)),
                "valid_pixels": self.n_valid[b],
            }
        out["combined_rmse_db_masked"] = float(np.mean([out["per_band"][b]["rmse_db_masked"] for b in BANDS]))
        return out
