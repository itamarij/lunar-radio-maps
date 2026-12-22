# Iron-Jobes: ray-tracing physics with residual U-Nets

This is the README we sent with the submission, with its paths updated for this repo and the final validation score added.
Commands run from the top folder of the repo.

## Method

The prediction is a weighted average of three networks: two copies of our U-Net and one residual U-Net trained separately by Asaf.
Every network predicts both bands, and every network corrects a physics map that `predict` computes for that sample.
The physics is our own PyTorch code (`lunar/` and `submission/lunar_asaf/`), a lightweight copy of the mechanisms in the dataset's ray tracer.
It covers the direct path with the ITU-R P.2040 slab transmission at every terrain crossing, first and second diffuse bounces, scattering from ground behind hills, and specular ground reflection.
A gain per mechanism and band, plus a few line-of-sight correction terms, is fitted by least squares in dB on 300 train maps.
We read the Sionna RT 1.1.0 source to learn which mechanisms matter.
Sionna is not used to train or run these models.
Asaf separately re-ran Sionna RT on some dataset maps to study the label noise, and none of that output went into the models.

Our network takes 26 input channels: the physics map and each mechanism alone for both bands, line-of-sight features, slope, radial slope, curvature, incidence and elevation angles, height relative to the TX, log distance, and the TX height above ground.
It is a U-Net with 6 levels (64 to 1024 channels), batch norm, max pooling, and transposed convolutions, with 82.4M parameters.

Asaf's network is a residual U-Net with pre-norm GroupNorm blocks, GELU, an ASPP bottleneck, and FiLM conditioning on the TX height, with 31.8M parameters.
It takes 32 input features, which include the same kind of ray-traced mechanism maps.

Each network averages its predictions over the 8 rotations and mirrors of the input.
Our two copies are averaged with equal weight, and that average is blended with Asaf's network using one set of weights per band (`weights/blend.json`).
Asaf's network runs on two versions of its inputs, which differ only in the two slab-loss channels.
In the first version the loss is taken on the line to the pixel center, as in its training data.
In the second it is averaged over subpixel receivers.
The weights for ours / first version / second version are 0.187 / 0.700 / 0.113 at 415 MHz and 0.302 / 0.600 / 0.098 at 5.8 GHz.
They were chosen on val with train-only networks.

Built on U-Net (Ronneberger et al., 2015), FiLM (Perez et al., 2018), ASPP (Chen et al., 2017), group normalization (Wu and He, 2018), and ITU-R P.2040.

## Training recipe

No outside data or outside pretrained weights were used.

| checkpoint | trained on | training |
| --- | --- | --- |
| `weights/f_w64_e60_ema.pt` | train | 60 epochs with weight EMA (0.999) |
| `weights/final_w64_e40.pt` | train + val | 40 epochs |
| `weights/asaf/cnn_K2_LAP.pt` | train | checkpoint from epoch 15, step 96,450 |

Our two runs use batch 16, AdamW (lr 1e-3, weight decay 1e-4), 200 steps of linear warmup then cosine decay to 1% of the peak, gradient clipping at 1.0, bfloat16 autocast, and random rotations and mirrors.
The loss is the masked MSE in dB with equal band weights, plus 0.5 times the masked MSE of 1-pixel finite differences.
The shipped epoch is the one that scored best on 300 val maps.
Each of these two runs used one GPU on UW's Hyak cluster.

To reproduce our two networks from scratch, put the challenge files in `data/` and run:

```bash
export PYTHONPATH=.
# 1. Physics fits (both outputs already ship in results/)
python scripts/fit_formula.py
python scripts/raytrace_formula.py --train-maps 300
# 2. Physics cache, about 5.2 MB per map
python scripts/precompute_physics.py --physics rt --split train --out data/physics_rt31 --device cuda
python scripts/precompute_physics.py --physics rt --split val --out data/physics_rt31 --device cuda
# 3. Training
D="--cache data/physics_rt31 --drop lit_q0,lit_q1,lit_q2,lit_q3,log1p_edge_dist --width 64 --amp bf16 --band-weights equal"
python scripts/train.py $D --name f_w64_e60_ema --epochs 60 --ema 0.999
python scripts/train.py $D --name final_w64_e40 --epochs 40 --train-on-val
```

Asaf's training code went to the organizers with the submission and is not in this repo.
His network's loss is the masked MSE plus a term on the smoothed Laplacian of the dB map (`--k2-loss`).

## Environment

- Python 3.10.22, CUDA 13.0 (bundled with the PyPI torch wheel).
- `pip install -r requirements.txt`
- No other install steps.
  The physics kernels run through `torch.compile`.
  If compiling fails, the code warns once and runs the same kernels uncompiled, with differences of at most about 0.1 dB in our check.
  Setting `LUNAR_COMPILE=0` skips compiling.

## Inference

```bash
python run_submission.py --split test --data-root <data dir> \
    --predictor submission/predictor.py --out outputs/test
```

No `--opt` flags are needed.
The first calls compile the physics kernels and are slow.
`run_submission.py` leaves the first 10 calls out of the timing.
Nothing is carried over between `predict` calls.
We made the test maps in two steps and averaged them with `scripts/merge_maps.py`.
Step 1 was the full ensemble with only the second version of Asaf's inputs, on an NVIDIA L40 with `run_submission.py`: 0.190 `seconds_per_map` (`outputs/test/runtime.json`).
Step 2 added the first version, on an Apple M3 Pro with `scripts/rerun_asaf.py`.
`predict` computes the same average in one call.
We have not timed that combined call on the L40.

## Validation result

Masked RMSE on val, using only the two train-only networks (`f_w64_e60_ema` and `cnn_K2_LAP`).

| predictions | val samples | 415 MHz | 5.8 GHz |
| --- | --- | --- | --- |
| step 1 only | all 2,330 | 2.129 | 2.394 |
| final blend | all 2,330 | 2.114 | 2.380 |
| step 1 only | 60 | 2.143 | 2.401 |
| final blend | the same 60 | 2.130 | 2.389 |

We scored the final blend on all of val after submitting (`results/final_blend_val.json`).
`final_w64_e40` is left out of these scores because it was trained on val.
