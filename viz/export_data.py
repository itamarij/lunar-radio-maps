"""Export the data behind the visualization page (viz/index.html) into viz/data/.

    python viz/export_data.py --model runs/x_combo/best.pt          # one checkpoint, run here

    python viz/export_data.py --model runs/f_w64_e60_ema/best.pt \
        --saved ours=outputs/blend_44395991/ours,asaf=outputs/asaf_fixed_val,asaf_sub=outputs/blend_44395991/asaf \
        --blend build/final_fixed/work/Iron-Jobes_code/weights/blend.json --val-json results/final_blend_val.json

With --saved, the prediction is the blend of maps saved by run_submission.py (or scripts/rerun_asaf.py), weighted as
in --blend, and --model only supplies the physics map. The final blend's train-only members never saw val.

One val terrain with 51 transmitter positions, 415 MHz. For every position: the model's prediction,
the simulator's truth and its validity mask. For the hero position (nearest the tile centre), also the
free-space loss, the physics formula's map and the network's correction. Arrays are saved as base64 text. Maps are stored as uint8,
0.5 dB steps from 30 dB; the per-map errors in meta.json are computed here at full precision.
"""

import argparse
import base64
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "submission"))
from lunar.data import Split, load_metadata  # noqa: E402
from lunar.training import RT_CHANNELS, rt_channels  # noqa: E402
from predictor import Predictor  # noqa: E402

DB0, DBSTEP = 30.0, 0.5          # uint8 code k means DB0 + k * DBSTEP dB
CORR_STEP = 0.125                # correction code k means (k - 128) * CORR_STEP dB


def save(path, arr):
    """Binary arrays go out as base64 text: hosts that refuse raw binary files serve .txt."""
    path.write_text(base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode())


def db_u8(a):
    return np.clip(np.rint((a - DB0) / DBSTEP), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="runs/x_combo/best.pt")
    ap.add_argument("--terrain", default="2977")
    ap.add_argument("--device", default=None)
    ap.add_argument("--saved", default="", help="NAME=FOLDER,...: blend these saved val predictions instead")
    ap.add_argument("--blend", default="", help="blend.json whose 415 MHz weights go with --saved")
    ap.add_argument("--val-json", default="", help="JSON with the model's val scores, for meta.json")
    ap.add_argument("--out", default=str(HERE / "data"))
    args = ap.parse_args()
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = load_metadata()
    P = Predictor(meta, device, models=os.path.abspath(args.model), tta="1")
    saved = dict(kv.split("=", 1) for kv in args.saved.split(",") if kv)
    if saved:
        spec = json.loads(Path(args.blend).read_text())
        weights = dict(zip(spec["members"], spec["weights"]["415"]))
        assert set(weights) == set(saved) and abs(sum(weights.values()) - 1) < 1e-6, (weights, saved)
        print("blend at 415 MHz:", {k: round(v, 3) for k, v in weights.items()})
    split = Split("val")
    rows = split.index[split.index.terrain_id.astype(str) == args.terrain]
    if len(rows) != 51:
        raise SystemExit(f"terrain {args.terrain} has {len(rows)} transmitters in val, expected 51")
    hero = int(((rows.tx_row - 128) ** 2 + (rows.tx_col - 128) ** 2).values.argmin())
    f_hz = meta["bands_hz"]["415"]

    pred_u8, truth_u8, masks, lits, txs = [], [], [], [], []
    lit_ch = RT_CHANNELS.index("lit_frac")
    for j, i in enumerate(rows.index):
        s = split.sample(int(i))
        hm, (tr, tc), pl, m = s["hm"], s["tx"], s["pl"]["415"], s["mask"]["415"]
        sample = {"heightmap": hm, "tx_row": tr, "tx_col": tc, "tx_z_m": s["tx_z"], "tx_agl_m": s["tx_agl"]}
        if saved:
            pred = sum(w * np.load(Path(saved[k]) / "predictions" / f"pl415_{s['id']}.npy").astype(np.float32)
                       for k, w in weights.items())
        else:
            pred = P.predict(sample, "415").cpu().numpy()
        feats, base = rt_channels(s, P.formula, P.tables, device=device)
        lit = np.rint(np.asarray(feats[lit_ch], np.float32).clip(0, 1) * 3).astype(np.uint8)   # 2 bits a pixel
        rr, cc = np.mgrid[:256, :256]
        d3 = np.sqrt((rr - tr) ** 2 + (cc - tc) ** 2 + (s["tx_z"] - hm - 1.0) ** 2).clip(1.0)
        fspl = (20 * np.log10(d3) + 20 * np.log10(f_hz) - 147.55).astype(np.float32)
        rmse = lambda x: float(np.sqrt(((x - pl)[m] ** 2).mean()))
        txs.append({"row": int(tr), "col": int(tc), "z": float(s["tx_z"]), "agl": float(s["tx_agl"]),
                    "id": s["id"], "rmse_free_space": rmse(fspl), "rmse_physics": rmse(base[0]),
                    "rmse_model": rmse(pred)})
        pred_u8.append(db_u8(pred))
        truth_u8.append(db_u8(pl))
        masks.append(np.packbits(m.astype(np.uint8)))
        q = lit.reshape(-1, 4)
        lits.append((q[:, 0] << 6 | q[:, 1] << 4 | q[:, 2] << 2 | q[:, 3]).astype(np.uint8))
        if j == hero:
            corr = base[0] - pred                    # > 0: the network says the signal is stronger than physics
            hero_maps = [db_u8(fspl), db_u8(base[0]), db_u8(pred), db_u8(pl),
                         np.clip(np.rint(corr / CORR_STEP) + 128, 0, 255).astype(np.uint8)]
            hero_info = {"max_abs_correction_db": float(np.abs(corr).max())}
        print(f"  {j + 1}/51 {s['id']}  model {txs[-1]['rmse_model']:.2f} dB", flush=True)

    hm = np.asarray(split.hm[int(rows.hm_row.iloc[0])], np.float32)
    save(out / "heightmap_f32.b64.txt", hm)
    save(out / "pred_u8.b64.txt", np.stack(pred_u8))
    save(out / "truth_u8.b64.txt", np.stack(truth_u8))
    save(out / "mask_bits.b64.txt", np.stack(masks))
    save(out / "lit_u2.b64.txt", np.stack(lits))
    save(out / "hero_u8.b64.txt", np.stack(hero_maps))

    vj = Path(args.val_json) if args.val_json else ROOT / "results" / f"model_{Path(args.model).parent.name}_tta_val.json"
    val = json.loads(vj.read_text()) if vj.exists() else None
    pooled = lambda k: float(np.sqrt(np.mean([t[k] ** 2 for t in txs])))
    info = {
        "terrain": args.terrain, "split": "val", "band": "415 MHz", "grid": 256, "metres_per_pixel": 1.0,
        "rx_height_m": 1.0, "hm_min": float(hm.min()), "hm_max": float(hm.max()),
        "model": "final blend" if saved else Path(args.model).parent.name, "hero": hero, "txs": txs,
        "hero_layers": ["free_space", "physics", "model", "truth", "correction"], **hero_info,
        "terrain_rmse": {"free_space": pooled("rmse_free_space"), "physics": pooled("rmse_physics"),
                         "model": pooled("rmse_model")},
        "val_rmse_model": None if val is None else {b: val["per_band"][b]["rmse_db_masked"] for b in val["per_band"]},
        "val_maps": None if val is None else val.get("samples", val.get("config", {}).get("val_maps")),
        "model_width": None if val is None or saved else val["config"].get("width"),
        "encoding": {"db0": DB0, "db_step": DBSTEP, "corr_step": CORR_STEP},
    }
    (out / "meta.json").write_text(json.dumps(info, indent=1) + "\n")
    total = sum(f.stat().st_size for f in out.iterdir())
    print(f"wrote {out} ({total / 1e6:.1f} MB); terrain RMSE {info['terrain_rmse']}")


if __name__ == "__main__":
    main()
