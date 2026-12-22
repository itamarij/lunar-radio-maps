"""How long predict() takes per map, split into the physics inputs and the networks, for several widths.

    python submission/time_widths.py --ckpt runs/h_check/best.pt --widths 24,32,48,64

The physics part is timed with the real Predictor on val maps. The network part uses untrained networks
of each width (speed does not depend on the weights), with and without the 8-view TTA and in float32
and bf16. A predict() call costs about physics + (models x network), which must stay under 500 ms.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predictor import Predictor, build_model  # noqa: E402
from lunar.data import Split, load_metadata  # noqa: E402


def timed(fn, sync, reps):
    for _ in range(3):
        fn()
    sync()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t) / reps * 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="a trained checkpoint, for the inputs and the physics")
    ap.add_argument("--widths", default="24,32,48,64")
    ap.add_argument("--maps", type=int, default=30)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(dev.type, lambda: None)
    if dev.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    P = Predictor(load_metadata(), args.device, models=os.path.abspath(args.ckpt), tta="0")
    split = Split("val")
    samples = []
    for i in range(args.maps):
        s = split.sample(i)
        samples.append({"heightmap": s["hm"], "tx_row": s["tx"][0], "tx_col": s["tx"][1],
                        "tx_z_m": s["tx_z"], "tx_agl_m": s["tx_agl"]})
    P.predict(samples[0], "415")                               # warm-up (torch.compile of the physics)
    sync()
    t = time.perf_counter()
    for s in samples:
        P.predict(s, "415")
    sync()
    whole = (time.perf_counter() - t) / len(samples) * 1000
    print(f"predict() with the trained checkpoint, no TTA: {whole:.0f} ms per map")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    x1 = torch.randn(1, len(P.keep), 256, 256, device=dev)
    x8 = x1.repeat(8, 1, 1, 1)
    print("network only, ms per map (one network):")
    print("  width   params   1 view fp32   8 views fp32   8 views bf16")
    with torch.no_grad():
        net_24 = None
        for w in [int(s) for s in args.widths.split(",")]:
            m = build_model(dict(ck["config"], width=w), ck["stats"]).to(dev).eval()
            n = sum(p.numel() for p in m.parameters()) / 1e6
            r = [timed(lambda: m(x1), sync, 20), timed(lambda: m(x8), sync, 10)]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                r.append(timed(lambda: m(x8), sync, 10))
            print(f"  {w:>5}  {n:>6.1f}M  {r[0]:>11.1f}  {r[1]:>13.1f}  {r[2]:>13.1f}")
            if w == ck["config"]["width"]:
                net_24 = r[0]
    if net_24 is not None:
        print(f"physics inputs alone: about {whole - net_24:.0f} ms per map "
              f"(predict minus one width-{ck['config']['width']} network)")


if __name__ == "__main__":
    main()
