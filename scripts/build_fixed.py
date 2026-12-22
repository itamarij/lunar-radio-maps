"""Fill build/final_fixed: the first package (build/final_insurance) plus a second pass of Asaf's network on corrected inputs."""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, PKG = (ROOT / f"build/{d}/work/Iron-Jobes_code" for d in ("final_insurance", "final_fixed"))
SHARE = {"415": 0.7, "58": 0.6}                          # share of the corrected pass
old = json.load(open(SRC / "weights/blend.json"))
W = {b: [(1 - s) * old["weights"][b][0], s, (1 - s) * old["weights"][b][1]] for b, s in SHARE.items()}
json.dump({"members": ["ours", "asaf", "asaf_sub"], "weights": W,
           "note": "asaf: his network on the inputs it was trained with. asaf_sub: the same network with the two slab-loss "
                   "channels averaged over subpixel receivers. weights = (1 - share) * first blend + share * asaf",
           "share": SHARE, "first_blend": old}, open(PKG / "weights/blend.json", "w"), indent=2)
shutil.copy(ROOT / "submission/predictor.py", PKG / "code/predictor.py")
for f in ("rerun_asaf.py", "merge_maps.py"):
    shutil.copy(ROOT / "scripts" / f, PKG / "code/scripts" / f)
s = (SRC / "README.md").read_text()


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)


rep("Our two copies are averaged with equal weight, and that average is blended with Asaf's network using one weight per band: 0.624 / 0.376 at 415 MHz and 0.756 / 0.244 at 5.8 GHz.\n"
    "The weights minimize the masked squared error on val and were fitted with train-only networks (`code/scripts/blend.py`).\n",
    f"Our two copies are averaged with equal weight, and that average is blended with Asaf's network using one set of weights per band (`weights/blend.json`).\n"
    f"Asaf's network runs on two versions of its inputs, which differ only in the two slab-loss channels.\n"
    f"In the first version the loss is taken on the line to the pixel center, as in its training data.\n"
    f"In the second it is averaged over subpixel receivers.\n"
    f"The weights for ours / first version / second version are {W['415'][0]:.3f} / {W['415'][1]:.3f} / {W['415'][2]:.3f} at 415 MHz and {W['58'][0]:.3f} / {W['58'][1]:.3f} / {W['58'][2]:.3f} at 5.8 GHz.\n"
    f"They were chosen on val with train-only networks.\n")
rep("The reported runtime is 0.190 `seconds_per_map` on an NVIDIA L40.\n",
    "We made the test maps in two steps and averaged them with `code/scripts/merge_maps.py`.\n"
    "Step 1 was the full ensemble with only the second version of Asaf's inputs, on an NVIDIA L40 with `run_submission.py`: 0.190 `seconds_per_map` (`outputs/test/runtime.json`).\n"
    "Step 2 added the first version, on an Apple M3 Pro with `code/scripts/rerun_asaf.py`.\n"
    "`predict` computes the same average in one call.\n"
    "We have not timed that combined call on the L40.\n")
i = s.index("## Validation result")
s = s[:i] + """## Validation result

Masked RMSE on val, using only the two train-only networks (`f_w64_e60_ema` and `cnn_K2_LAP`).

| predictions | val samples | 415 MHz | 5.8 GHz |
| --- | --- | --- | --- |
| step 1 only | all 2,330 | 2.129 | 2.394 |
| step 1 only | 60 | 2.143 | 2.401 |
| final blend | the same 60 | 2.130 | 2.389 |

We did not score the final blend on all of val.
`final_w64_e40` is left out of these scores because it was trained on val.
"""
(PKG / "README.md").write_text(s)
t = json.load(open(SRC / "team_info.json")); t["inference_hardware"] = "NVIDIA L40 and Apple M3 Pro"
(PKG / "team_info.json").write_text(json.dumps(t, indent=2) + "\n")
print(json.dumps(W))
