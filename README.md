# Lunar radio maps

Given a heightmap of lunar terrain and a transmitter position, this predicts how much a radio signal weakens at every point on the map.
It covers 415 MHz and 5.8 GHz on tiles of 256 x 256 m, with one value per meter.

This is the Iron-Jobes entry in the [First Lunar Pathloss Radio Map Prediction Challenge](https://lunarradiomapchallenge.github.io) (ICASSP 2027), by Itamar Iron-Jobes and Asaf Iron-Jobes.

[![The 3D viewer, with our model on one side of a seam and the simulation on the other](viz/preview.jpg)](https://itamarij.github.io/lunar-radio-maps/viz/)

[Open the 3D viewer](https://itamarij.github.io/lunar-radio-maps/viz/) to fire rays at the terrain and compare our predictions with the simulation.

## How it works

1. A small ray tracer written in PyTorch computes a physics map for the sample: the direct path, loss through hills, scattering off the ground, and reflections.
2. Three neural networks each correct that map. Two are copies of a U-Net by Itamar, and one is a residual U-Net by Asaf.
3. Each network averages its predictions over the 8 rotations and mirrors of the terrain, then the three are blended with one set of weights per band.

[submission/README.md](submission/README.md) has the full method and training recipe.

## Results

Error on all 2,330 validation maps, as RMSE in dB over the pixels the simulator resolved. Lower is better.

| | 415 MHz | 5.8 GHz |
| --- | --- | --- |
| Distance only (free space) | 10.69 | 17.55 |
| Our physics, no network | 2.98 | 3.23 |
| Physics and networks | 2.11 | 2.38 |

The last row uses only the two networks that never trained on validation data.
Its blend weights were chosen on these same maps, so it is slightly optimistic.
The test rankings are not out yet.

## Run it

You need Python 3.10 and the dataset from the challenge's [Kaggle page](https://www.kaggle.com/t/1e9cf1fa5c774010a6922e98abb60449) (about 9 GB) unpacked into `data/`.
An NVIDIA or Apple GPU helps a lot.

```bash
git clone https://github.com/itamarij/lunar-radio-maps
cd lunar-radio-maps
pip install -r requirements.txt
pip install -e .
```

Download the weights (787 MB) from the [release page](https://github.com/itamarij/lunar-radio-maps/releases/tag/v1.0) and put them here:

```
weights/f_w64_e60_ema.pt
weights/final_w64_e40.pt
weights/asaf/cnn_K2_LAP.pt
```

Then predict with the organizers' script:

```bash
git clone https://github.com/anderspearson206/lunar-radiomap-challenge reference/lunar-radiomap-challenge
python reference/lunar-radiomap-challenge/final_submission/run_submission.py --split val --data-root data \
    --predictor submission/predictor.py --out outputs/val --device cuda --limit 20
```

Use `--device mps` on a Mac.
An M3 Pro takes about 1.5 seconds per map, so the script will say it is over the 500 ms limit.
The validation score this prints is flattering, because `final_w64_e40.pt` trained on the validation maps.
Add `--opt models=weights/f_w64_e60_ema.pt` for a fair one.

The tests run without the dataset:

```bash
for t in tests/test_*.py; do python $t; done
```

The viewer needs a local server:

```bash
python -m http.server 8000
```

Then open http://localhost:8000/viz/.

## What is here

| folder | contents |
| --- | --- |
| `lunar/` | ray tracer, physics fit, U-Net and training code |
| `submission/` | the predictor we submitted, and Asaf's network in `lunar_asaf/` |
| `scripts/` | training, fitting, blending and scoring |
| `viz/` | the 3D viewer and the script that exports its data |
| `notebooks/` | a first look at the dataset |
| `replica/` | a slow C ray tracer for studying how the dataset was made, not used by the models |
| `results/` | scores and fitted physics weights |
| `hyak/` | job scripts for the University of Washington's Hyak cluster |
| `tests/` | checks for the physics and the networks |

Some scripts, such as `build_fixed.py` and `make_kaggle_final.py`, put together our own submission files and will not run without them.
Asaf's training code is not in this repo.

## Credits

The dataset is from the challenge organizers and is licensed CC BY 4.0. The viewer includes one terrain from it.
`lunar/official/` holds unmodified files from the [challenge repo](https://github.com/anderspearson206/lunar-radiomap-challenge), MIT licensed.
Our code and weights are under the [MIT license](LICENSE).

If you use the dataset, the organizers ask you to cite RadioLunaDiff (Torrado et al., ICASSP 2026).
