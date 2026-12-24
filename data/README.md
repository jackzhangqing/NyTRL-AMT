# Example records

[Figures 1–3](../README.md#survey-coverage-and-interference-characteristics) show the surveys and signal characteristics. [Figures 4 and 5](../README.md#nytrl-workflow-and-training-targets) explain the workflow and training targets.

Load the six NPZ files with `allow_pickle=False`. Each contains one-dimensional arrays sampled at 150 Hz. Verify the files with [SHA256SUMS](SHA256SUMS).

## Field training excerpts

Each file covers one 6,400-sample block (42.67 s) from a different station in the training collection. The two components are independent examples and cannot be paired to estimate impedance.

| File | Component | Samples | File size |
| --- | --- | ---: | ---: |
| [A](field/train_a_Ex.npz) | Electric $E_x$ | 6,400 | 13,654 bytes |
| [B](field/train_b_Hy.npz) | Magnetic $H_y$ | 6,400 | 29,461 bytes |

Each file pairs the observed `record` with two binary detector estimates. The original random draws and processing version for `archived_mask` are unknown. The detector generates `mask` from the excerpt alone with seed 0.

| Excerpt | Samples selected by `archived_mask` | Samples selected by `mask` | Disagreements |
| --- | ---: | ---: | ---: |
| A | 3,200 | 1,600 | 1,600 |
| B | 6,400 | 6,400 | 0 |

Check the regenerated masks from the repository root.

```python
from pathlib import Path
import numpy as np
from nytrl.mask import make_mask

for path in sorted(Path("data/field").glob("train_*.npz")):
    with np.load(path, allow_pickle=False) as bundle:
        np.testing.assert_array_equal(make_mask(bundle["record"], seed=0), bundle["mask"])
```

## Synthetic inputs

Each example adds interference to the same field background. The three float64 arrays contain 3200 samples each (21.33 s) and satisfy `observation = background + interference`. The background serves only as a reference for signal addition.

| File | Source of the input |
| --- | --- |
| [composite.npz](synthetic/composite.npz) | Three archived arrays repacked without amplitude changes |
| [square.npz](synthetic/square.npz) | Reconstructed from the simulation definition with two cycles and a 65-degree phase offset |
| [triangular.npz](synthetic/triangular.npz) | Reconstructed from opposite transient responses starting at sample indices 100 and 1500 |
| [impulse.npz](synthetic/impulse.npz) | Reconstructed from three pairs of opposite impulses |

[synthetic.py](../nytrl/synthetic.py) generates the three single-type inputs. The triangular disturbance uses the analytical response of a second-order system on its own simulation grid.

These 3200-sample inputs illustrate signal addition. They are too short for a 6000-sample network window. The 12,800-sample record and reference mask in Fig. 9 are not included, so these examples alone cannot reproduce the detection scores.

## Detector and training demo

Run these commands from the repository root.

```bash
python -m nytrl.mask --demo --seed 0 --output mask.npy
python -m nytrl.train
```

The [demo generator](../nytrl/demo.py) creates 19,200-sample test signals with three sinusoidal bursts over Gaussian noise. Training and validation use separate seeds. Only the mask command writes a file.

## Using your own records

To create a mask for a single component, use `python -m nytrl.mask trace.npy --seed 0 --output trace_mask.npy`. The detector expects a one-dimensional real array at its original amplitude scale. It also reads the `record` array in an NPZ file. The amplitude threshold depends on the scale of the observations.

For training, prepare separate `train_*.npz` and `valid_*.npz` files in a folder outside the public repository. Each must contain a one-dimensional `record` array with at least 6000 samples. At least 6400 samples are needed for a complete block at every detector scale. Reserve different stations for training and validation.

```bash
python -m nytrl.train --field PATH
```

Replace `PATH` with the folder containing these files. The bundled excerpts alone do not provide a validation set. By default the detector runs before window extraction. To use a stored mask, pass `--mask-source mask` or `--mask-source archived_mask`. Each archive must contain the corresponding binary array matching the length of `record`.
