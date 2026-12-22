"""predictor.py for the organizers' run_submission.py: our physics-residual U-Net, optionally blended
with Asaf's networks.

Each predict() call rebuilds every input for its own map from the heightmap and TX (nothing is kept
between calls), runs the networks, optionally over the 8 rotations and mirrors, and returns that
band's map in dB. Two groups of networks can take part:
    ours   our U-Nets: the physics formula's map plus the mean network correction
    asaf   Asaf's networks (scripts/train_transformer.py on asaf-branch), run the way his own
           predictor.py runs them, with his input features (the lunar_asaf package)
Within a group the maps are averaged; the groups are mixed with one weight per band (blend).

    python run_submission.py --split val --data-root data --predictor submission/predictor.py \
        --out outputs/val --opt models=weights/f_w48.pt

Options (--opt key=value):
    models  comma-separated checkpoints of ours (best.pt files), relative to the folder above this one.
            Default: every .pt file in weights/. Several are averaged. "none" leaves our group out.
    models415, models58
            per-band checkpoints of ours (e.g. copies fine-tuned on one band's loss), used for that
            band in place of models. Default: every .pt file in weights/415/ (weights/58/), or models if
            that folder has none. Every checkpoint of ours, in either band, must share one input cache.
    asaf    the same for Asaf's checkpoints. Default: every .pt file in weights/asaf/ (none: no group).
    blend   JSON file with the per-band group weights, written by scripts/blend.py.
            Default: weights/blend.json if it exists, else equal weights.
    tta     1 averages the 8 rotations and mirrors (default), 0 runs each network once.
    amp     bf16 (default) runs the networks in bfloat16 autocast on CUDA; off runs them in float32.
"""

import glob
import os
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)            # the package root: weights/ lives here
# The lunar package ships next to this file; in the development repo it is one level up.
sys.path.insert(0, HERE if os.path.isdir(os.path.join(HERE, "lunar")) else ROOT)
sys.path.insert(0, HERE)                # lunar_asaf always ships next to this file

import json                                                     # noqa: E402

from lunar.data import BANDS                                    # noqa: E402
from lunar.model import UNet                                    # noqa: E402
from lunar.physics_formula import PhysicsFormula                # noqa: E402
from lunar.raytrace import SlabTable                            # noqa: E402
from lunar.training import DIHEDRAL, augment, quad_range, rt_channels, unaugment   # noqa: E402


def kept_channels(cfg, stats):
    drop = {c for c in cfg.get("drop", "").split(",") if c}
    return [c for c in stats["channels"] if c not in drop]


def build_model(cfg, stats):
    attention = tuple(int(s) for s in cfg["attention"].split(",") if s)
    widths = tuple(int(s) for s in cfg.get("widths", "").split(",") if s) or None
    n_out = len(BANDS) * (2 if cfg.get("aux_mask", 0) else 1)
    return UNet(len(kept_channels(cfg, stats)), out_channels=n_out, width=cfg["width"], attention=attention,
                widths=widths, smooth=cfg.get("smooth", False), aspp=cfg.get("aspp", False))


def checkpoint_paths(spec, folder):
    """--opt value -> checkpoint paths: "none", a comma-separated list, or (empty) every .pt in folder."""
    if spec == "none":
        return []
    paths = [p for p in spec.split(",") if p] or sorted(glob.glob(os.path.join(ROOT, folder, "*.pt")))
    return [p if os.path.isabs(p) else os.path.join(ROOT, p) for p in paths]


class Predictor:
    def __init__(self, metadata, device, models="", models415="", models58="", asaf="", blend="", tta="1",
                 amp="bf16", **options):
        if options:
            raise ValueError(f"unknown options: {sorted(options)}")
        self.device = torch.device(device)
        self.tta = tta == "1"
        self.amp = amp == "bf16" and self.device.type == "cuda"
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        self.groups = {}
        if models == "none" and (models415 or models58):
            raise ValueError("models=none leaves our group out, so models415 / models58 would be ignored")
        if models != "none":
            shared = checkpoint_paths(models, "weights")
            ours = {}
            for b, spec in (("415", models415), ("58", models58)):
                if spec == "none":
                    raise ValueError(f"models{b}=none: leave it out to use models for that band")
                ours[b] = checkpoint_paths(spec, os.path.join("weights", b)) or shared
            if any(ours.values()):
                missing = [b for b in BANDS if not ours[b]]
                if missing:
                    raise FileNotFoundError(f"no checkpoints of ours for band(s) {missing}: give models, or "
                                            f"models{missing[0]} (or .pt files in weights/{missing[0]}/)")
                self._init_ours(ours)
                self.groups["ours"] = self._predict_ours
        theirs = checkpoint_paths(asaf, os.path.join("weights", "asaf"))
        if theirs:
            self.asaf = AsafNets(theirs, metadata, self.device, self.tta, self.amp)
            self.groups["asaf"] = self.asaf.predict
        if not self.groups:
            raise FileNotFoundError("no checkpoints: put .pt files in weights/ (ours) or weights/asaf/ (Asaf's)")

        # per-band weight of each group
        path = blend or os.path.join(ROOT, "weights", "blend.json")
        path = path if os.path.isabs(path) else os.path.join(ROOT, path)
        if blend or (os.path.exists(path) and len(self.groups) > 1):
            spec = json.loads(open(path).read())
            if "asaf_sub" in spec["members"] and "asaf" in self.groups:
                # his networks a second time, with the slab loss averaged over the subpixel receivers
                self.groups["asaf_sub"] = lambda sample, band: self.asaf.predict(sample, band, center=False)
            if sorted(spec["members"]) != sorted(self.groups):
                raise ValueError(f"{path} blends {spec['members']}, but the loaded groups are {sorted(self.groups)}")
            self.weights = {b: dict(zip(spec["members"], spec["weights"][b])) for b in BANDS}
        else:
            self.weights = {b: {g: 1.0 / len(self.groups) for g in self.groups} for b in BANDS}
        for b in BANDS:
            if abs(sum(self.weights[b].values()) - 1.0) > 1e-6:
                raise ValueError(f"band {b}: blend weights {self.weights[b]} do not add up to 1")

    @torch.no_grad()
    def predict(self, sample, band):
        out = 0.0
        for g, fn in self.groups.items():
            w = self.weights[band][g]
            if w:
                out = out + w * fn(sample, band)
        return out

    def _init_ours(self, paths_by_band):
        """paths_by_band: band -> checkpoint paths. Each checkpoint is loaded once, even if both bands use it."""
        paths = list(dict.fromkeys(p for b in BANDS for p in paths_by_band[b]))
        cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
        stats, cfg = cks[0]["stats"], cks[0]["config"]
        zero = lambda c: [z for z in c.get("zero", "").split(",") if z]
        for p, ck in zip(paths, cks):
            # The inputs are built once per call for every network, so all of them must want the same
            # inputs, scaled the same way.
            if ck["stats"] != stats or kept_channels(ck["config"], stats) != kept_channels(cfg, stats) \
                    or zero(ck["config"]) != zero(cfg):
                raise ValueError(f"{p}: trained on a different cache or input channels than {paths[0]}")
            if ck["config"]["inputs"] != "physics" or not ck["config"]["residual"]:
                raise ValueError(f"{p}: this predictor handles physics-input, residual networks only")
            if ck["formula"] != cks[0]["formula"]:
                raise ValueError(f"{p}: uses a different physics formula than {paths[0]}")

        nets = {}
        for p, ck in zip(paths, cks):
            m = build_model(ck["config"], stats)
            m.load_state_dict(ck["model"])
            nets[p] = m.to(self.device).eval()
        self.models = {b: [nets[p] for p in paths_by_band[b]] for b in BANDS}
        self.ours_paths = {b: list(paths_by_band[b]) for b in BANDS}

        f = cks[0]["formula"]
        self.formula = PhysicsFormula(f["log_gains"], f["w"], f.get("info"))
        self.tables = {b: SlabTable(b, self.device) for b in BANDS}
        names = list(stats["channels"])
        keep = kept_channels(cfg, stats)
        self.keep = [names.index(c) for c in keep]
        self.quad = quad_range(keep)
        self.zero = [keep.index(c) for c in cfg.get("zero", "").split(",") if c]
        self.mean = torch.tensor(stats["channel_mean"], dtype=torch.float32)[self.keep, None, None].to(self.device)
        self.std = torch.tensor(stats["channel_std"], dtype=torch.float32)[self.keep, None, None].to(self.device)
        self.views = DIHEDRAL if self.tta else [(0, False)]

    @torch.no_grad()
    def _predict_ours(self, sample, band):
        s = {"hm": sample["heightmap"], "tx": (int(sample["tx_row"]), int(sample["tx_col"])),
             "tx_z": float(sample["tx_z_m"]), "tx_agl": float(sample["tx_agl_m"])}
        feat, base = rt_channels(s, self.formula, self.tables, device=str(self.device))
        # Training read these channels from a float16 cache, so round them the same way.
        x = torch.from_numpy(feat[self.keep].astype(np.float16).astype(np.float32)).to(self.device)
        x = ((x - self.mean) / self.std)[None]
        x[:, self.zero] = 0.0
        # All views in one batch: one forward pass per network.
        xs = torch.cat([augment([x], k, flip, self.quad)[0] for k, flip in self.views])
        b = BANDS.index(band)
        corr = torch.zeros(base.shape[1:], device=self.device)
        models = self.models[band]       # this band's networks (the shared list unless models<band> is set)
        for m in models:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                out = m(xs)[:, :len(BANDS)].float()
            for j, (k, flip) in enumerate(self.views):
                corr += unaugment(out[j:j + 1], k, flip)[0, b]
        corr /= len(models) * len(self.views)
        return torch.from_numpy(base[b]).to(self.device) + 10.0 * corr


def _with_fallback(compiled, fn):
    """compiled(*args), or fn(*args) from the first failure on (with one warning)."""
    state = {"compiled": compiled}

    def call(*args, **kwargs):
        c = state["compiled"]
        if c is not None:
            try:
                return c(*args, **kwargs)
            except Exception as e:      # noqa: BLE001 - any compile failure: run the plain function
                warnings.warn(f"torch.compile failed for {getattr(fn, '__name__', fn)} "
                              f"({type(e).__name__}: {e}); falling back to plain PyTorch")
                state["compiled"] = None
        return fn(*args, **kwargs)
    return call


class AsafNets:
    """Asaf's checkpoints, run as his predictor.py (asaf-branch d0d457f) runs them: his input features
    for this map, all views in one batch, the mean over views, then clamped to the dataset's range.
    Several checkpoints are averaged. Imported only when his checkpoints are used."""

    def __init__(self, paths, metadata, device, tta, amp):
        # lunar_asaf compiles its physics kernels with torch.compile when it is imported, with no way back
        # if compiling fails at the first call (no C compiler, an unsupported GPU). While it is imported,
        # torch.compile hands out a wrapper that falls back to plain PyTorch, as lunar/physics.py does.
        real_compile = torch.compile
        torch.compile = lambda fn, **kw: _with_fallback(real_compile(fn, **kw), fn)
        try:
            from lunar_asaf.features import BANDS as A_BANDS, d4_apply, d4_invert, feature_settings, input_features
            from lunar_asaf.model import ARCHS, output_to_db
            from lunar_asaf import raytrace, rtfeat
        finally:
            torch.compile = real_compile
        self.BANDS, self.d4_apply, self.d4_invert = A_BANDS, d4_apply, d4_invert
        self.input_features, self.output_to_db = input_features, output_to_db
        self.raytrace, self.rtfeat = raytrace, rtfeat
        self.device, self.amp = device, amp
        self.hm_range = tuple(metadata["heightmap_range_m"])
        self.pl_range = tuple(metadata["pathloss_range_db"])
        self.nets = []
        for p in paths:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if list(self.hm_range) != list(ck["hm_range"]) or list(self.pl_range) != list(ck["pl_range"]):
                raise ValueError(f"{p}: metadata.json ranges differ from the ones the model was trained with")
            m = ARCHS[ck.get("arch", "tfm_unet")](**ck["model_config"])
            m.load_state_dict(ck["model"])
            self.nets.append({"model": m.to(device).eval(), "residual": ck["residual"], "fs": feature_settings(ck),
                              "formula_w": {b: torch.tensor(ck["formula_weights"][b], device=device)
                                            for b in A_BANDS}})
        self.ks = range(8 if tta else 1)

    def _rt(self, hm, tx, tx_z, tx_agl, cfg, rt=None):
        """His ray-tracing channels, as in the cache he trained on. With subpixel receivers, raytrace.mechanisms
        now returns slab_db averaged over them; his cache was made when it was the loss on the line to the
        pixel center, so those two channels are computed that way here."""
        rt = self.rtfeat.raytrace_features(hm, tx, tx_z, tx_agl, cfg) if rt is None else rt
        _, _, gr, gc = self.raytrace.normals(hm[0])
        pos = self.raytrace.tx_position((float(tx[0, 0]), float(tx[0, 1])), tuple(hm.shape[1:]), cfg["tx_frame"])
        _, slab = self.raytrace.crossing_loss(hm[0], (gr, gc), (*pos, float(tx_z[0])), self.rtfeat._tables(hm.device))
        for b, v in slab.items():
            rt[0, self.rtfeat.RT_KEYS.index(f"slab_db_{b}")] = v.clamp(max=self.rtfeat.PL_CAP)
        return rt

    @torch.no_grad()
    def predict(self, sample, band, center=True):
        dev = self.device
        hm = torch.as_tensor(sample["heightmap"], dtype=torch.float32, device=dev)[None]
        tx = torch.tensor([[sample["tx_row"], sample["tx_col"]]], dtype=torch.float32, device=dev)
        tx_z = torch.tensor([sample["tx_z_m"]], dtype=torch.float32, device=dev)
        tx_agl = torch.tensor([sample["tx_agl_m"]], dtype=torch.float32, device=dev)
        total, feats = 0.0, {}
        for n in self.nets:
            fs = n["fs"]
            # networks fed the same features share one computation within this call
            key = repr((fs, {b: w.tolist() for b, w in n["formula_w"].items()}))
            if key not in feats:
                rt = self._rt(hm, tx, tx_z, tx_agl, fs["rt_cfg"]) if center and any(c.startswith("rt_") for c in fs["names"]) \
                    else None
                x, formula = self.input_features(hm, tx, tx_z, n["formula_w"], self.hm_range, fs["names"],
                                                 fs["bounce_cfg"], tx_agl=tx_agl, tx_frame=fs["tx_frame"],
                                                 rt_cfg=fs["rt_cfg"], rt=rt)
                feats[key] = (torch.cat([self.d4_apply(x, k) for k in self.ks]), formula)
            xb, formula = feats[key]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                out = n["model"](xb, tx_agl.expand(len(self.ks))).float()
            out = torch.stack([self.d4_invert(out[i], k) for i, k in enumerate(self.ks)]).mean(0)
            pl = self.output_to_db(out[self.BANDS.index(band)], formula[band][0], self.pl_range, n["residual"])
            total = total + pl.clamp(*self.pl_range)
        return total / len(self.nets)
