"""Train a U-Net on top of the physics, scoring on val after every epoch.

    python scripts/train.py --name residual_physics
    python scripts/train.py --name rt_wide --cache data/physics_rt --widths 48,64,96,128,160
    python scripts/train.py --name hybrid --attention 16,8
    python scripts/train.py --name plain --inputs plain --no-residual
    python scripts/train.py --name residual_physics --resume       # continue after a stop
    python scripts/train.py --name residual_physics --eval         # score best.pt on all of val
    python scripts/train.py --name rt_wide --eval --tta            # average the 8 rotations / mirrors
    python scripts/train.py --name ens --eval --ensemble rt_a,rt_b # average several runs' corrections
    python scripts/train.py --name final --train-on-val ...        # final model: train + val
    python scripts/train.py --name sanity --overfit 8 --epochs 300 # can it memorize 8 maps?

Needs the caches from scripts/precompute_physics.py (--cache picks data/physics or data/physics_rt).
Everything for a run goes in runs/<name>/: config.json, log.csv, last.pt (every epoch), best.pt.

The best epoch is picked by the official score's shape, sum over bands of RMSE_b / ref_b, with
ref_b the physics base's RMSE on the same val maps (so the untrained model scores exactly 2.0).
By default the loss weights the bands the same way (see lunar.training.score_band_weights).
"""

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from lunar.data import BANDS, REPO_ROOT, default_device, load_metadata, result_json
from lunar.model import UNet, n_params
from lunar.scoring import Scorer
from lunar.training import (derived_channels, masked_huber, n_derived, pool_masked)  # noqa: E402
from lunar.training import (CACHE_DIR, DIHEDRAL, CachedMaps, augment, grad_loss, masked_loss, noise_weights,
                            quad_range, score_band_weights, unaugment)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--inputs", default="physics", choices=("physics", "plain"))
    ap.add_argument("--residual", action=argparse.BooleanOptionalAction, default=True,
                    help="add the network's output to the physics base (default) or to a constant")
    ap.add_argument("--cache", default=str(CACHE_DIR), help="cache root with train/ and val/ inside")
    ap.add_argument("--attention", default="", help="grid sizes for attention, e.g. 16,8 (default none)")
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--widths", default="", help="channels per level from full resolution down, e.g. "
                                                  "48,64,96,128,160 (overrides --width)")
    ap.add_argument("--band-weights", default="score",
                    help="loss weights per band: score (match the official score), equal, or e.g. 1.2,1")
    ap.add_argument("--drop", default="", help="comma-separated cached channels to leave out")
    ap.add_argument("--smooth", action="store_true",
                    help="anti-aliased pooling and bilinear upsampling instead of max pooling / transposed convs")
    ap.add_argument("--noise-weight", type=float, default=0.0,
                    help="if > 0: weight pixels by 1 / (estimated truth noise variance + this, in dB^2)")
    ap.add_argument("--aux-mask", type=float, default=0.0,
                    help="if > 0: also predict the validity masks, with this weight on their BCE loss")
    ap.add_argument("--aspp", action="store_true", help="add an ASPP block at the bottom of the U-Net")
    ap.add_argument("--zero", default="", help="comma-separated channels to set to 0 (same network shape as "
                                                "with them, so same-seed runs start from the same weights)")
    ap.add_argument("--grad-loss", type=float, default=0.5,
                    help="add this weight times the squared error of the 1 px differences (0 = off); "
                         "0.5 beat 0 on 3/3 seeds in small tests")
    ap.add_argument("--train-maps", type=int, default=0, help="train on a fixed random subset of this many maps")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200, help="steps of linear learning-rate warmup")
    ap.add_argument("--compile", action="store_true",
                    help="run the training forward pass through torch.compile: about 11%% faster per epoch on MPS, "
                         "but not bit-identical (a 15-epoch test scored 1.6514 vs 1.6492, within noise)")
    ap.add_argument("--block", default="conv", choices=("conv", "res", "convnext"), help="U-Net block type")
    ap.add_argument("--down", default="pool", choices=("pool", "conv"), help="downsampling: max pool or 2x2 stride-2 conv")
    ap.add_argument("--film", action="store_true", help="FiLM-condition every block on the TX height")
    ap.add_argument("--mix", action="store_true", help="two output heads mixed per pixel by the lit fraction")
    ap.add_argument("--extra", default="", help="derived input channels: best_mech, lit_edge (comma-separated)")
    ap.add_argument("--grad-scales", default="1", help="scales (avg-pool factors) for the gradient loss, e.g. 1,2,4")
    ap.add_argument("--pool-mse", type=float, default=0.0, help="weight of MSE on average-pooled maps")
    ap.add_argument("--pool-scales", default="2,4,8")
    ap.add_argument("--huber-frac", type=float, default=0.0,
                    help="use Huber instead of MSE for this fraction of the epochs, then MSE")
    ap.add_argument("--huber-delta", type=float, default=3.0, help="Huber threshold in dB")
    ap.add_argument("--init", default="", help="start from these weights (a best.pt / last.pt path) with a fresh "
                    "optimizer, for fine-tuning tails")
    ap.add_argument("--sched", default="cosine", choices=("cosine", "const"),
                    help="after warmup: cosine down to 1%% of --lr, or constant --lr (for SWA tails)")
    ap.add_argument("--swa-every", type=int, default=0,
                    help="if > 0, average the weights every this many steps (SWA); the average is scored each "
                    "epoch after a batch-norm refresh, and saved as best.pt when it scores best")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="also keep an exponential moving average of the weights with this decay per step "
                         "(e.g. 0.999); both are scored each epoch and the better one is saved")
    ap.add_argument("--train-cache", default="", help="train cache folder (default <cache>/train)")
    ap.add_argument("--train-on-val", action="store_true",
                    help="also train on every val map (for the final model; val scores are then not honest)")
    ap.add_argument("--val-maps", type=int, default=300, help="fixed val maps scored every epoch")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 5)) - 1,
                    help="data loader processes (default: the Slurm CPUs minus one, or 4)")
    ap.add_argument("--device", default=default_device(), help="default: cuda, else mps, else cpu")
    ap.add_argument("--amp", default="off", choices=("off", "bf16"),
                    help="bf16: run the network in bfloat16 autocast (loss stays float32). Much faster on "
                         "NVIDIA GPUs; not yet checked for score on this task, so off by default")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overfit", type=int, default=0, help="train and score on the first N train maps only")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval", action="store_true", help="score runs/<name>/best.pt on every val map")
    ap.add_argument("--tta", action="store_true", help="with --eval: average over the 8 rotations / mirrors")
    ap.add_argument("--ensemble", default="", help="with --eval: comma-separated runs whose corrections are "
                                                   "averaged (they must share a cache)")
    return ap.parse_args()


def kept_channels(cfg, stats):
    drop = {c for c in cfg.get("drop", "").split(",") if c}
    unknown = drop - set(stats["channels"])
    if unknown:
        raise ValueError(f"--drop names channels not in the cache: {sorted(unknown)}")
    return [c for c in stats["channels"] if c not in drop]


def extras(cfg):
    return tuple(e for e in cfg.get("extra", "").split(",") if e)


def build_model(cfg, stats):
    attention = tuple(int(s) for s in cfg["attention"].split(",") if s)
    widths = tuple(int(s) for s in cfg.get("widths", "").split(",") if s) or None
    keep = kept_channels(cfg, stats)
    n_in = 2 if cfg["inputs"] == "plain" else len(keep) + n_derived(extras(cfg))
    n_out = len(BANDS) * (2 if cfg.get("aux_mask", 0) else 1)

    def spec(name):
        i = stats["channels"].index(name)
        return keep.index(name), stats["channel_mean"][i], stats["channel_std"][i]
    return UNet(n_in, out_channels=n_out, width=cfg["width"], attention=attention, widths=widths,
                smooth=cfg.get("smooth", False), aspp=cfg.get("aspp", False), block=cfg.get("block", "conv"),
                down=cfg.get("down", "pool"), film=spec("tx_agl") if cfg.get("film") else None,
                mix=spec("lit_frac") if cfg.get("mix") else None)


def band_weights(cfg, stats):
    spec = cfg.get("band_weights", "equal")
    if spec == "equal":
        return None
    if spec == "score":
        if "base_rmse_db" not in stats:
            raise ValueError("this cache has no base_rmse_db; rebuild it or use --band-weights equal")
        return score_band_weights([stats["base_rmse_db"][b] for b in BANDS])
    return [float(v) for v in spec.split(",")]


def correction(models, x, tta, quad=None):
    """The networks' mean correction (B, 2, H, W), in units of 10 dB, optionally over the 8 dihedral views.
    Extra outputs (the auxiliary mask logits) are ignored."""
    if not models:                      # no networks: the base alone
        return 0.0
    views = DIHEDRAL if tta else [(0, False)]
    out = 0
    for m in models:
        for k, flip in views:
            out = out + unaugment(m(augment([x], k, flip, quad)[0])[:, :len(BANDS)], k, flip)
    return out / (len(models) * len(views))


def predict(models, batch, base_const, residual, device, tta=False, quad=None):
    """Prediction in dB, (B, 2, H, W)."""
    models = models if isinstance(models, (list, tuple)) else [models]
    base = batch["formula"].to(device) if residual else base_const
    return base + 10.0 * correction(models, batch["x"].to(device), tta, quad)


@torch.no_grad()
def evaluate(models, loader, meta, base_const, residual, device, tta=False, quad=None, official=True):
    """Masked RMSE per band. official=True runs the organizers' metric (plus SSIM, PSNR, per-map stats);
    official=False computes only the masked RMSE, in float64 over whole batches, which is all training
    needs. The two agree to float rounding (tests/test_model.py checks it); the fast one skips about
    95% of the scoring time."""
    models = models if isinstance(models, (list, tuple)) else [models]
    for m in models:
        m.eval()
    if not official:
        se, n = torch.zeros(len(BANDS), dtype=torch.float64), torch.zeros(len(BANDS), dtype=torch.float64)
        for batch in loader:
            pred = predict(models, batch, base_const, residual, device, tta, quad).cpu().double()
            m = batch["mask"]
            se += ((pred - batch["pl"].double()) ** 2 * m).sum(dim=(0, 2, 3))
            n += m.sum(dim=(0, 2, 3))
        rmse = (se / n).sqrt().tolist()
        return {"per_band": {b: {"rmse_db_masked": r} for b, r in zip(BANDS, rmse)},
                "combined_rmse_db_masked": float(np.mean(rmse))}
    scorer = Scorer(meta)
    for batch in loader:
        pred = predict(models, batch, base_const, residual, device, tta, quad).cpu().numpy()
        pl, mask = batch["pl"].numpy(), batch["mask"].numpy()
        for j in range(pred.shape[0]):
            for k, b in enumerate(BANDS):
                scorer.update(b, pred[j, k], pl[j, k], mask[j, k])
    return scorer.results()


def score_of(res, ref, bands=BANDS):
    """The official score's shape: sum over bands of RMSE / reference RMSE."""
    return sum(res["per_band"][b]["rmse_db_masked"] / ref[b] for b in bands)


def selection_bands(cfg):
    """The bands best.pt is picked on: all of them, unless --band-weights gives a band zero weight. A
    one-band fine-tune (e.g. 1,0) lets the other band get worse, so the two-band score would keep its
    starting point as the best epoch."""
    spec = cfg.get("band_weights", "equal")
    if spec in ("equal", "score"):
        return BANDS
    return tuple(b for b, w in zip(BANDS, (float(v) for v in spec.split(","))) if w > 0)


def check_caches(stats, folders):
    for folder in folders:
        split = Path(folder).name
        info = json.loads((Path(folder) / "info.json").read_text())
        if info["formula_weights_sha256"] != stats["formula_weights_sha256"]:
            raise ValueError(f"the {split} cache was made with different physics weights than train; "
                             "rerun scripts/precompute_physics.py for both splits")
        if "val" in str(info["formula_info"].get("splits", "")):
            raise ValueError("the physics weights were fit with val data, so val scores would be dishonest")


def save_atomic(obj, path):
    """torch.save to a temporary file, then rename it into place. A job preempted mid-save leaves the
    previous checkpoint intact instead of a truncated one that cannot be resumed from."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    run = REPO_ROOT / "runs" / args.name
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True   # picks the fastest conv algorithm for the fixed 256x256 input
    meta = load_metadata()
    ensemble = [n for n in args.ensemble.split(",") if n]
    if args.eval and ensemble:
        cfg = json.loads((REPO_ROOT / "runs" / ensemble[0] / "config.json").read_text())
    elif args.resume or args.eval:
        cfg = json.loads((run / "config.json").read_text())
    else:
        if (run / "last.pt").exists():
            raise SystemExit(f"{run} already has a run; use --resume, or pick a new --name")
        cfg = {k: v for k, v in vars(args).items() if k not in ("resume", "eval", "name", "tta", "ensemble")}
        cfg["train_cache"] = cfg["train_cache"] or str(Path(cfg["cache"]) / "train")
        run.mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    # runs from before these options existed
    cfg.setdefault("cache", str(CACHE_DIR))
    cfg.setdefault("train_cache", str(Path(cfg["cache"]) / "train"))
    cfg.setdefault("band_weights", "equal")
    cfg.setdefault("train_on_val", False)
    cfg.setdefault("ema", 0.0)
    for k_, v_ in (("drop", ""), ("smooth", False), ("noise_weight", 0.0), ("aux_mask", 0.0), ("widths", ""),
                   ("zero", ""), ("grad_loss", 0.0), ("train_maps", 0), ("compile", False), ("amp", "off"),
                   ("init", ""), ("sched", "cosine"), ("swa_every", 0), ("block", "conv"), ("down", "pool"),
                   ("film", False), ("mix", False), ("extra", ""), ("grad_scales", "1"), ("pool_mse", 0.0),
                   ("pool_scales", "2,4,8"), ("huber_frac", 0.0), ("huber_delta", 3.0)):
        cfg.setdefault(k_, v_)
    # LUNAR_CACHE_LOCAL: read the cache from a copy (hyak/train.sbatch puts one on the node's SSD).
    # config.json keeps the real path, so the run still resumes or evaluates anywhere without it.
    local = os.environ.get("LUNAR_CACHE_LOCAL")
    if local:
        home = str(Path(cfg["cache"]))
        if str(Path(cfg["train_cache"])).startswith(home):
            cfg["train_cache"] = local + str(Path(cfg["train_cache"]))[len(home):]
        cfg["cache"] = local
        print(f"reading the cache from {local}")
    val_dir = Path(cfg["cache"]) / "val"

    if args.eval:
        # Scale inputs with the stats each model was trained with, stored in its checkpoint,
        # so rebuilding a cache later cannot silently change an old run's score.
        names = ensemble or [args.name]
        cks = [torch.load(REPO_ROOT / "runs" / n / "best.pt", map_location=device, weights_only=False) for n in names]
        stats = cks[0]["stats"]
        if any(c["stats"] != stats for c in cks):
            raise ValueError("ensemble members were trained on different caches")
        check_caches(stats, [val_dir])
    else:
        train_cache = Path(cfg["train_cache"])
        stats = json.loads((train_cache / "stats.json").read_text())
        check_caches(stats, [train_cache, val_dir])
        # Everything needed to use best.pt later, besides the code: the input scaling and the physics weights.
        cache_info = json.loads((train_cache / "info.json").read_text())
        formula_bytes = (REPO_ROOT / cache_info["formula_weights"]).read_bytes()
        if hashlib.sha256(formula_bytes).hexdigest() != stats["formula_weights_sha256"]:
            raise ValueError(f"{cache_info['formula_weights']} changed after the cache was built; "
                             "rerun scripts/precompute_physics.py for both splits")
        formula_json = json.loads(formula_bytes)

    base_const = torch.tensor([stats["pl_mean_db"][b] for b in BANDS], device=device)[None, :, None, None]
    folder = {"train": Path(cfg["train_cache"]), "val": val_dir}
    keep = kept_channels(cfg, stats)
    quad = quad_range(keep)
    zero = [c for c in cfg["zero"].split(",") if c]
    if set(zero) - set(keep):
        raise ValueError(f"--zero names channels that are not inputs: {sorted(set(zero) - set(keep))}")
    mk = lambda split, **kw: CachedMaps(folder[split], stats, inputs=cfg["inputs"], channels=keep, zero=zero,
                                        extra=extras(cfg), **kw)
    loader = lambda ds, **kw: torch.utils.data.DataLoader(ds, batch_size=cfg["batch"], **kw)

    if args.eval:
        models = []
        for n, ck in zip(names, cks):
            c = json.loads((REPO_ROOT / "runs" / n / "config.json").read_text())
            if kept_channels(c, stats) != keep:
                raise ValueError("ensemble members use different input channels")
            m = build_model(c, stats).to(device)
            m.load_state_dict(ck["model"])
            models.append(m)
        val_all = mk("val")
        base_res = evaluate([], loader(val_all, num_workers=args.workers), meta, base_const, cfg["residual"], device) \
            if cfg["residual"] else None
        res = evaluate(models, loader(val_all, num_workers=args.workers), meta, base_const, cfg["residual"],
                       device, tta=args.tta, quad=quad)
        tag = args.name + ("_tta" if args.tta else "")
        res["run"], res["config"], res["members"], res["tta"] = args.name, cfg, names, args.tta
        if base_res:
            res["base"] = {b: base_res["per_band"][b]["rmse_db_masked"] for b in BANDS}
            res["score_vs_base"] = score_of(res, res["base"])
        out = REPO_ROOT / "results" / f"model_{tag}_val.json"
        out.write_text(result_json(res))
        for b in BANDS:
            r = res["per_band"][b]
            extra = f"  (base {res['base'][b]:.3f})" if base_res else ""
            print(f"{b:>4}: {r['rmse_db_masked']:.3f} dB{extra}  bias {r['bias_db']:+.2f}  "
                  f"median map {r['per_map_rmse_median']:.2f}  worst {r['per_map_rmse_worst']:.2f}")
        print(f"combined: {res['combined_rmse_db_masked']:.3f} dB on all {len(val_all)} val maps"
              + (f", score vs base {res['score_vs_base']:.4f} (2 = base)" if base_res else "") + f" -> {out}")
        return

    model = build_model(cfg, stats).to(device)
    if cfg["init"] and not args.resume:
        model.load_state_dict(torch.load(cfg["init"], map_location=device, weights_only=False)["model"])
        print(f"starting from the weights in {cfg['init']}")
    fwd = torch.compile(model) if cfg["compile"] else model     # shares model's weights; saved state_dicts stay plain
    ema = None
    if cfg["ema"]:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg["ema"]), use_buffers=True)
    swa = None
    if cfg["swa_every"]:
        from torch.optim.swa_utils import AveragedModel, update_bn
        swa = AveragedModel(model)          # equal-weight average of the parameters; BN stats refreshed below
    weights = band_weights(cfg, stats)
    sel = selection_bands(cfg)          # bands best.pt is picked on
    if sel != BANDS:
        print(f"best.pt is picked on band(s) {', '.join(sel)} only (--band-weights {cfg['band_weights']})")
    if cfg["overfit"]:
        rows = np.arange(cfg["overfit"])
        train_ds = mk("train", rows=rows, augment=False)
        val_ds = mk("train", rows=rows)
    else:
        rows = None
        if cfg["train_maps"]:
            n_train = len(np.load(Path(cfg["train_cache"]) / "index.npy"))
            rows = np.sort(np.random.default_rng(0).choice(n_train, cfg["train_maps"], replace=False))
        train_ds = mk("train", augment=True, rows=rows)
        if cfg["train_on_val"]:
            train_ds = torch.utils.data.ConcatDataset([train_ds, mk("val", augment=True)])
            print("training on train + val: the val scores below are not honest")
        n_val = len(np.load(val_dir / "index.npy"))
        val_rows = np.sort(np.random.default_rng(0).choice(n_val, min(cfg["val_maps"], n_val), replace=False))
        val_ds = mk("val", rows=val_rows)
    batch = min(cfg["batch"], len(train_ds))
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=batch, shuffle=True, drop_last=True,
                                           num_workers=args.workers, persistent_workers=args.workers > 0,
                                           pin_memory=device.type == "cuda")
    # In-process loading: faster than spawning workers every epoch, and it draws from the global RNG
    # exactly as the old 2-worker loader did, so the training data order matches older runs seed for seed.
    val_dl = loader(val_ds, num_workers=0)

    steps_per_epoch = len(train_dl)
    total = cfg["epochs"] * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    warm = min(cfg["warmup"], total // 10)

    def lr_scale(step):                       # linear warmup, then cosine down to 1% of the peak
        if step < warm:
            return (step + 1) / warm
        if cfg["sched"] == "const":
            return 1.0
        p = (step - warm) / max(total - warm, 1)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    # reference RMSE per band for the score: the residual base on the same val maps
    ref_res = evaluate([], val_dl, meta, base_const, cfg["residual"], device, official=False)
    ref = {b: ref_res["per_band"][b]["rmse_db_masked"] for b in BANDS}

    start, best = 1, float("inf")
    if args.resume:
        ck = torch.load(run / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        if ema is not None:
            ema.load_state_dict(ck["ema"])
        if swa is not None:
            swa.load_state_dict(ck["swa"])
        torch.set_rng_state(ck["rng"].cpu())    # map_location moved it to the GPU
        print(f"resuming after epoch {ck['epoch']} (best so far {best:.4f})")

    shape = cfg.get("widths") or f"width {cfg['width']}"
    print(f"{args.name}: {cfg['inputs']} inputs ({len(keep) if cfg['inputs'] == 'physics' else 2} channels), "
          f"{'physics' if cfg['residual'] else 'constant'} base, attention {cfg['attention'] or 'none'}, "
          f"{shape}, {n_params(model) / 1e6:.2f}M params, band weights {weights or 'equal'}"
          + (", smooth resampling" if cfg["smooth"] else "") + (f", noise weights eps {cfg['noise_weight']}" if cfg["noise_weight"] else "")
          + (f", aux mask {cfg['aux_mask']}" if cfg["aux_mask"] else "")
          + (f", grad loss {cfg['grad_loss']}" if cfg["grad_loss"] else "") + (", ASPP" if cfg.get("aspp") else "")
          + (f", zeroed {len(zero)} channels" if zero else ""))
    if cfg["noise_weight"]:
        names = stats["channels"]
        li, ci = keep.index("lit_frac"), keep.index("cos_inc")
        unscale = lambda x, i, name: x[:, i] * stats["channel_std"][names.index(name)] + stats["channel_mean"][names.index(name)]
    print(f"{len(train_ds)} train maps, {steps_per_epoch} steps per epoch, {len(val_ds)} maps scored per epoch")
    print(f"score reference (base on these val maps): " + "  ".join(f"{b} {ref[b]:.3f}" for b in BANDS) + "\n")

    log_path = run / "log.csv"
    fields = ["epoch", "train_rmse_415", "train_rmse_58", "val_415", "val_58", "val_combined", "val_score",
              "lr", "epoch_s"] + (["ema_score"] if ema is not None else []) + (["swa_score"] if swa is not None else [])
    if not log_path.exists():
        with open(log_path, "w", newline="") as fh:
            csv.writer(fh).writerow(fields)

    def log(row):
        with open(log_path, "a", newline="") as fh:
            csv.writer(fh).writerow([row[k] for k in fields])
        print(f"epoch {row['epoch']:>3}  train {row['train_rmse_415']:6.3f} {row['train_rmse_58']:6.3f}  "
              f"val {row['val_415']:6.3f} {row['val_58']:6.3f}  combined {row['val_combined']:6.3f}  "
              f"score {row['val_score']:.4f}" + (f"  ema {row['ema_score']:.4f}" if "ema_score" in row else "")
              + (f"  swa {row['swa_score']:.4f}" if "swa_score" in row else "")
              + f"  lr {row['lr']:.1e}  {row['epoch_s']:.0f}s", flush=True)

    if start == 1:   # epoch 0: the untrained model. In residual mode this must equal the base (score 2).
        res = evaluate(model, val_dl, meta, base_const, cfg["residual"], device, quad=quad, official=False)
        log({"epoch": 0, "train_rmse_415": float("nan"), "train_rmse_58": float("nan"),
             "val_415": res["per_band"]["415"]["rmse_db_masked"], "val_58": res["per_band"]["58"]["rmse_db_masked"],
             "val_combined": res["combined_rmse_db_masked"], "val_score": score_of(res, ref), "lr": 0.0,
             "epoch_s": 0.0, **({"ema_score": score_of(res, ref)} if ema is not None else {}),
             **({"swa_score": score_of(res, ref)} if swa is not None else {})})
        if cfg["init"]:      # a fine-tune must beat its starting point to replace it
            best = score_of(res, ref, sel)
            save_atomic({"model": model.state_dict(), "epoch": 0, "val": res["combined_rmse_db_masked"],
                         "score": best, "ema": False, "config": cfg, "stats": stats, "formula": formula_json},
                        run / "best.pt")

    for epoch in range(start, cfg["epochs"] + 1):
        model.train()
        t0 = time.time()
        sq = torch.zeros(len(BANDS), device=device)
        for batch_ in train_dl:
            x = batch_["x"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["amp"] == "bf16"):
                out = fwd(x)
            out = out.float()
            base = batch_["formula"].to(device) if cfg["residual"] else base_const
            pred = base + 10.0 * out[:, :len(BANDS)]
            mask_b = batch_["mask"].to(device)
            pw = noise_weights(unscale(x, li, "lit_frac"), unscale(x, ci, "cos_inc"), cfg["noise_weight"]) \
                if cfg["noise_weight"] else None
            truth = batch_["pl"].to(device)
            loss, per_band = masked_loss(pred, truth, mask_b, weights, pw)
            if cfg["huber_frac"] and epoch <= cfg["huber_frac"] * cfg["epochs"]:
                loss = masked_huber(pred, truth, mask_b, cfg["huber_delta"])[0]
            if cfg["grad_loss"]:
                g = 0.0
                scales = [int(v) for v in cfg["grad_scales"].split(",")]
                for sc in scales:
                    pp, tt, mm = (pred, truth, mask_b) if sc == 1 else pool_masked(pred, truth, mask_b, sc)
                    g = g + grad_loss(pp, tt, mm, weights)
                loss = loss + cfg["grad_loss"] * g / len(scales)
            if cfg["pool_mse"]:
                scales = [int(v) for v in cfg["pool_scales"].split(",")]
                loss = loss + cfg["pool_mse"] * sum(masked_loss(*pool_masked(pred, truth, mask_b, sc), weights)[0]
                                                    for sc in scales) / len(scales)
            if cfg["aux_mask"]:
                loss = loss + cfg["aux_mask"] * torch.nn.functional.binary_cross_entropy_with_logits(
                    out[:, len(BANDS):], mask_b.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            if swa is not None and sched.last_epoch % cfg["swa_every"] == 0:
                swa.update_parameters(model)
            sq += per_band.detach()
        if not torch.isfinite(sq).all():
            raise FloatingPointError(f"training loss became non-finite in epoch {epoch}")
        train_rmse = (10 * torch.sqrt(sq / steps_per_epoch)).tolist()   # mean of batch MSEs, as dB
        res = evaluate(model, val_dl, meta, base_const, cfg["residual"], device, quad=quad, official=False)
        score = score_of(res, ref)
        cands = [(score_of(res, ref, sel), model.state_dict(), res)]
        row = {"epoch": epoch, "train_rmse_415": train_rmse[0], "train_rmse_58": train_rmse[1],
               "val_415": res["per_band"]["415"]["rmse_db_masked"], "val_58": res["per_band"]["58"]["rmse_db_masked"],
               "val_combined": res["combined_rmse_db_masked"], "val_score": score, "lr": sched.get_last_lr()[0]}
        if ema is not None:
            ema_res = evaluate(ema.module, val_dl, meta, base_const, cfg["residual"], device, quad=quad, official=False)
            row["ema_score"] = score_of(ema_res, ref)
            cands.append((score_of(ema_res, ref, sel), ema.module.state_dict(), ema_res))
        if swa is not None:
            # Averaged weights need batch-norm statistics of their own: one pass over 32 train batches.
            update_bn((b_["x"].to(device) for _, b_ in zip(range(32), train_dl)), swa.module)
            swa_res = evaluate(swa.module, val_dl, meta, base_const, cfg["residual"], device, quad=quad, official=False)
            row["swa_score"] = score_of(swa_res, ref)
            cands.append((score_of(swa_res, ref, sel), swa.module.state_dict(), swa_res))
        row["epoch_s"] = time.time() - t0
        log(row)
        s_best, sd, r_best = min(cands, key=lambda c: c[0])
        if s_best < best:
            best = s_best
            save_atomic({"model": sd, "epoch": epoch, "val": r_best["combined_rmse_db_masked"], "score": s_best,
                         "ema": sd is not cands[0][1], "config": cfg, "stats": stats, "formula": formula_json},
                        run / "best.pt")
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "epoch": epoch, "best": best, "rng": torch.get_rng_state(), "config": cfg,
                     **({"ema": ema.state_dict()} if ema is not None else {}),
                     **({"swa": swa.state_dict()} if swa is not None else {})}, run / "last.pt")
    print(f"\nbest val score (on {len(val_ds)} maps, 2 = base): {best:.4f}.  Score it on all of val with --eval.")


if __name__ == "__main__":
    main()
