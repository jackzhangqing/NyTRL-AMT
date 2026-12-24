# NyTRL for audio-magnetotelluric data

**Suppressing structured interference in audio-magnetotelluric data through noise-centric self-supervised learning**

Qing Zhang, Rujun Chen, Xinming Wu and HongChun Yao

<!-- [Interactive project page](https://jackzhangqing.github.io/NyTRL-AMT/) · -->

[Data guide](data/README.md) · [Python modules](nytrl/)

<!-- · [Download ZIP](https://github.com/jackzhangqing/NyTRL-AMT/archive/refs/heads/main.zip) -->

## Abstract

Anthropogenic interference can distort impedance estimates in audio-magnetotelluric (AMT) surveys. In a field dataset from 1,170 stations across three survey areas in China, we found that many disturbances recur more regularly than natural electromagnetic fluctuations. Noisy-target reversed learning (NyTRL) exploits this difference without requiring clean training targets. A multiscale detector identifies intervals in which a one-dimensional convolutional network learns to reconstruct the contaminated observation. We subtract the reconstruction only within those intervals.

In synthetic tests with composite interference, NyTRL brought apparent resistivity and phase closer to the reference curves. At a station in Guizhou, it reduced low-frequency excursions in both responses. At Shanshulin, the responses varied more smoothly across periods, although some low-frequency anomalies remained.

## Survey coverage and interference characteristics

[![Figure 1. Survey locations, station counts and mean record lengths for northeastern China, Guizhou and Shanshulin.](docs/assets/Fig01-survey-areas.png)](docs/assets/Fig01-survey-areas.pdf)

**Figure 1. Survey coverage in China, 2018–2024.** Of the 1,170 stations, 211 were in northeastern China, 871 in Guizhou and 88 at Shanshulin. Mean record length was greatest in northeastern China. [Open the original PDF](docs/assets/Fig01-survey-areas.pdf).

![Figure 2. Two examples of each of seven interference patterns in AMT records.](docs/assets/Fig02-interference-types.png)

**Figure 2. Interference waveforms.** The rows show square waves, pulses, triangular disturbances, steps, quasi-sinusoidal oscillations, power-frequency interference and composite disturbances. Notice the small fluctuations superimposed on the plateaus.

![Figure 3. Time series and amplitude distributions for the AMT background, composite interference and their sum.](docs/assets/Fig03-signal-statistics.png)

**Figure 3. Waveforms and amplitude distributions.** The mixture retains the plateaus and oscillations of the interference. The background introduces smaller variations within each plateau. Vertical scales differ between panels.

## NyTRL workflow and training targets

![Figure 4. The detector identifies candidate intervals, the network reconstructs the observation and the masked reconstruction is subtracted before the AMT responses are assessed.](docs/assets/Fig04-nytrl-workflow.png)

**Figure 4. NyTRL workflow.** A multiscale detector marks intervals likely to contain interference. The network sees the entire window, but only the marked samples contribute directly to the reconstruction loss. Subtracting the masked reconstruction leaves the observations outside these intervals unchanged.

[![Figure 5. Three training schemes use a clean signal, a second noisy observation or the input itself as the target.](docs/assets/Fig05-training-targets.png)](docs/assets/Fig05-training-targets.pdf)

**Figure 5. Choice of training target.** From left to right, the targets are a clean reference, a second noisy observation of the same signal and the contaminated input itself. NyTRL uses the third approach and treats the masked reconstruction as an estimate of interference. [Open the original PDF](docs/assets/Fig05-training-targets.pdf).

## Run a small example

The default training demo generates test signals in memory. To inspect the detector on field data, use the [two training excerpts](data/README.md#field-training-excerpts) and their paired masks. The four [synthetic examples](data/README.md#synthetic-inputs) illustrate signal addition separately.

Use Python 3.8 or later in an environment with compatible NumPy and PyTorch builds. The CPU checks used Python 3.8, NumPy 1.24.4 and PyTorch 2.3.0 or 2.4.1.

```bash
git clone --depth 1 https://github.com/jackzhangqing/NyTRL-AMT.git
cd NyTRL-AMT
python -m pip install -r requirements.txt
python -m nytrl.mask data/field/train_a_Ex.npz --seed 0 --output mask.npy
python -m nytrl.train
python -m unittest discover -s tests -v
```

The optional mask command writes a new numeric array and refuses to overwrite a file. Training regenerates the masks internally by default, so it does not depend on `mask.npy`. The demonstration draws 24 training windows and six validation windows for one epoch on CPU. It writes no model, plots or predictions. The tests check the data, network topology, detector and loss, including an independent NumPy calculation of MS-SSIM.

## Follow the method

1. **Detect candidate intervals** with [mask.py](nytrl/mask.py). Process each component at its recorded amplitude before extracting network windows. At each length of 800, 1600, 3200 and 6400 samples, generate one Gaussian surrogate per non-overlapping block, using the block mean and population standard deviation. The block votes when $\sigma\geq0.2$ and $\mathrm{SSIM}\leq0.1$. A partial block contributes zero at its own scale. Fuse the four votes in order of increasing length using $4b_1+3b_2+2b_3+b_4>3$. Integer tenths preserve the strict boundary. For example, the two longest scales alone cannot activate a sample.
2. **Extract paired windows** with [data.py](nytrl/data.py). Draw a record and a valid start uniformly with replacement. Crop the observation and mask at the same position. Centre and standardise the 6000-sample observation using its own population standard deviation. A constant window maps to zero. No additional notch filter is applied here.
3. **Reconstruct the observation** with [model.py](nytrl/model.py). The one-dimensional network follows Fig. 7. Four encoder stages with 48 channels reduce the length from 6000 through 3000, 1500 and 750 to 375. Concatenation is confined to the 750- and 1500-sample decoder stages. The decoder uses 96, 144, 96, 64 and 32 channels along the path and finishes with a linear $1\times1$ convolution. Batch normalisation and nearest-neighbour upsampling are implementation choices. The available working network has a different depth and skip layout.
4. **Apply the masked objective** with [loss.py](nytrl/loss.py). Both the prediction and the target are masked. The input remains intact. The MSE denominator is the full length $T$, including unselected samples.
5. **Optimise and select parameters** with [train.py](nytrl/train.py). Redraw training windows each epoch, keep validation windows fixed and retain the parameters with the smallest validation loss in memory. The CLI releases them on exit.

## Reconstruction objective

For each normalised observation $x_m$ define $y_m=M_m\odot x_m$ and $\hat y_m=M_m\odot g_\theta(x_m)$. The batch loss is

$$
\mathcal{L}=\frac{1}{B}\sum_{m=1}^{B}
\left[\frac{\lambda_1}{T}\lVert\hat y_m-y_m\rVert_2^2+
\lambda_2\left(1-Q(y_m,\hat y_m)\right)\right].
$$

$$
Q(a,b)=\left(\prod_{j=1}^{J-1}\mathrm{cs}_j(a,b)^{\alpha_j}\right)
\mathrm{SSIM}_J(a,b)^{\alpha_J}.
$$

The default weights are $\lambda_1=\lambda_2=1$. The five similarity exponents are `[0.0448, 0.2856, 0.3001, 0.2363, 0.1333]`. Use valid seven-sample Gaussian windows with standard deviation 1.5, unit data range, $K_1=0.01$ and $K_2=0.03$. Successive resolutions use average pooling by two. Average local coefficients within each trace before exponentiation, then combine resolutions separately for each trace. These five resolutions are distinct from the four detector block sizes.

The default follows the manuscript product, clipping coefficients to the real-valued range $[0,1]$ before fractional powers. The available source utility first maps each mean coefficient $c$ to $(c+1)/2$. Use `python -m nytrl.train --rescale` for that convention. The two choices can give different losses.

In normalised coordinates the recovered field is $x-M\odot g_\theta(x)$. An identity mapping makes the masked loss zero and removes the entire selected part of the record. Reduced skip connectivity limits direct copying. Low loss alone cannot demonstrate preservation of the natural field.

## Training settings and scope

| Setting | Small example | Manuscript schedule |
| --- | ---: | ---: |
| Window length | 6000 | 6000 |
| Training draws per epoch | 24 | 40,960 |
| Fixed validation draws | 6 | 10,240 |
| Batch size | 2 | 1024 |
| Epochs | 1 | 100 |
| Initial learning rate | 0.0001 | 0.0001 |

The `--schedule manuscript` option sets the reported counts and learning rate. It requires substantial memory and a user-supplied folder specified with `--field PATH`. See the [input format](data/README.md#using-your-own-records) for training and validation. Assign stations to splits before window sampling.

The reference uses Adam with betas (0.9, 0.99), epsilon $10^{-8}$, weight decay $10^{-4}$ and ReduceLROnPlateau with patience 10 and factor 0.5. The manuscript describes a qualitative review of persistence spectra. This release uses an epoch limit and implements no automatic spectral stopping test.

## Data access and provenance

| Item | Scope |
| --- | --- |
| Code | PyTorch reference implementation rebuilt from the manuscript and available source utilities |
| Original experiments | The original software environment, final training split and checkpoint provenance remain unverified. |
| Materials outside this release | Trained checkpoints, denoising outputs, experiment logs and evaluation pipelines |

The release includes two 6,400-sample excerpts from the training collection, each with archived and regenerated detector masks. No field validation records are included in this version. The station membership of the original training run cannot be verified from the available records.

The source project builds on Joey Litalien's PyTorch implementation of Noise2Noise. Its [MIT notice](UPSTREAM-LICENSE.txt) is retained for the upstream software. It does not cover the survey data or manuscript figures.
