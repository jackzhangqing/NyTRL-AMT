# Example records

The [three manuscript figures](../README.md#survey-coverage-and-interference-characteristics) show the survey areas, field interference and amplitude distributions. This version includes two short training excerpts and four synthetic examples. It includes no field validation records.

Each NPZ archive contains one-dimensional numeric arrays at 150 Hz. Load them with `allow_pickle=False`. The file [SHA256SUMS](SHA256SUMS) lists the six checksums.

## Field training excerpts

Each file covers one 6,400-sample block (42.67 s) from a different station in the training collection. The two components are independent examples and cannot be paired to estimate impedance.

| File | Component | Samples | File size |
| --- | --- | ---: | ---: |
| [A](field/train_a_Ex.npz) | Electric $E_x$ | 6,400 | 13,654 bytes |
| [B](field/train_b_Hy.npz) | Magnetic $H_y$ | 6,400 | 29,461 bytes |

Each file contains the observed `record`, the matching slice of the original `archived_mask` and a `mask` regenerated on the released excerpt alone with seed 0. Both masks are binary detector estimates. The original random draws and exact processing version are unknown.

In A, the archived mask selects 3,200 samples and the regenerated mask selects 1,600. The masks differ at 1,600 positions. In B, both masks select the entire interval. To check the regenerated masks, run the following from the repository root.

```python
from pathlib import Path
import numpy as np
from nytrl.mask import make_mask

for path in sorted(Path("data/field").glob("train_*.npz")):
    with np.load(path, allow_pickle=False) as bundle:
        np.testing.assert_array_equal(make_mask(bundle["record"], seed=0), bundle["mask"])
```

## Synthetic inputs

All four examples share the same relatively quiet field background. Each bundle has three float64 arrays of length 3200 (approximately 21.33 s). Sample by sample, `observation = background + interference`. The background is a field reference and is used here only to illustrate signal addition. It is never supplied as a training target.

| File | Source of the input |
| --- | --- |
| [composite.npz](synthetic/composite.npz) | Three archived arrays repacked without amplitude changes |
| [square.npz](synthetic/square.npz) | Reconstructed from the simulation definition with two cycles and a 65-degree phase offset |
| [triangular.npz](synthetic/triangular.npz) | Reconstructed from opposite transient responses starting at sample indices 100 and 1500 |
| [impulse.npz](synthetic/impulse.npz) | Reconstructed from three pairs of opposite impulses |

The single-type cases use the original input definitions in [synthetic.py](../nytrl/synthetic.py). The triangular case evaluates the analytical response of the specified second-order system. Its simulation time grid is separate from the AMT sample clock. The numerical tests compare the reconstruction against the packaged inputs.

These examples are shorter than a 6000-sample network window. The 12,800-sample detector illustration and its reference mask in Fig. 9 are outside this release. The synthetic arrays are unsuitable for reproducing the detection scores or field experiments.

## Detector and training demo

Run these commands from the repository root.

```bash
python -m nytrl.mask --demo --seed 0 --output mask.npy
python -m nytrl.train
```

The [demo generator](../nytrl/demo.py) creates a 19,200-sample test signal with three sinusoidal bursts over Gaussian noise. It uses separate seeds for training and validation. These signals are for checking the code only. The command above writes the binary detector mask to a new file. The training command regenerates its own masks in memory.

## Using your own records

To create a mask for a single component, use `python -m nytrl.mask trace.npy --seed 0 --output trace_mask.npy`. The detector expects a one-dimensional real array at its original amplitude scale. It also reads the `record` array in an NPZ file. The amplitude threshold depends on the scale of the observations.

For training, prepare separate `train_*.npz` and `valid_*.npz` files in a folder outside the public repository. Each must contain a one-dimensional `record` array with at least 6000 samples. At least 6400 samples are needed for a complete block at every detector scale. Reserve different stations for training and validation.

```bash
python -m nytrl.train --field PATH
```

Replace `PATH` with the folder containing these files. The bundled excerpts alone do not provide a validation set. By default the detector runs before window extraction. To use a stored mask, pass `--mask-source mask` or `--mask-source archived_mask`. Each archive must contain the corresponding binary array matching the length of `record`.

## Access

The complete field records for the two case studies are available from the corresponding authors upon reasonable request. Contact [Rujun Chen](mailto:chrujun@csu.edu.cn) or [Xinming Wu](mailto:xinmwu@ustc.edu.cn).
