# Example records

All arrays are one-dimensional, numeric and sampled at 150 Hz. Open each NPZ archive with `allow_pickle=False`. [SHA256SUMS](SHA256SUMS) lists the checksums of the seven bundles.

## Field excerpts

The release contains the first 38,400 samples (256 s) of one component from each of three different stations in the available training collection. Station identifiers and survey coordinates are omitted. Each excerpt comprises six complete 6400-sample detector blocks. A and B form the training subset of the demonstration. C is reserved for the validation example. These labels describe this small demonstration only.

| File | Component | Use in the demo |
| --- | --- | --- |
| [train_a_Ex.npz](field/train_a_Ex.npz) | Electric $E_x$ | Training |
| [train_b_Hy.npz](field/train_b_Hy.npz) | Magnetic $H_y$ | Training |
| [valid_c_Ey.npz](field/valid_c_Ey.npz) | Electric $E_y$ | Validation |

- `record` contains the observed amplitude in the source scale (float64).
- `mask` contains the binary decisions produced by [the reference detector](../nytrl/mask.py) with seed 0 on the excerpt (uint8).
- `archived_mask` contains the matching interval of the original stored detector mask (uint8). Neither detector mask provides independent ground truth.

The two masks differ at 4800 sample positions in excerpt A. They coincide in B and C. Both select the entire excerpt in B. The random draws and exact processing version used for the archived masks are unknown. Keep the two sources distinct when comparing methods. The training command regenerates masks by default. Use `--mask-source mask` or `--mask-source archived_mask` to read the corresponding stored arrays instead.

```python
import numpy as np
from nytrl.mask import make_mask

with np.load("data/field/train_a_Ex.npz", allow_pickle=False) as bundle:
    record = bundle["record"]
    np.testing.assert_array_equal(make_mask(record, seed=0), bundle["mask"])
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

## Access

The complete field records for the two case studies are available from the corresponding authors upon reasonable request. Contact [Rujun Chen](mailto:chrujun@csu.edu.cn) or [Xinming Wu](mailto:xinmwu@ustc.edu.cn).
