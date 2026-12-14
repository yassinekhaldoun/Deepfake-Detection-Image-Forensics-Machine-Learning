# AI-generated image detection

A CPU-based image classifier that uses Fourier spectra, RGB residuals and local pixel differences to distinguish camera photographs from generated images.

[Quick start](#quick-start) · [Results](#results) · [Method](#method) · [Reproduce the experiments](#reproduce-the-experiments) · [Contributors](#contributors)

On [RAISE](https://loki.disi.unitn.it/RAISE/download.html) photographs and [Synthbuster](https://zenodo.org/records/10066460) Midjourney images, RGB features alone reached **98.6% mean accuracy** across five train/test splits. The experiment covers one generator and one source of photographs.

## Quick start

The repository includes a [trained model](models/detector.joblib) and sample images. With Python 3.11 or 3.12, run the following in PowerShell.

```powershell
git clone https://github.com/yassinekhaldoun/Deepfake-Detection-Image-Forensics-Machine-Learning.git image-forensics
cd image-forensics
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy scipy pandas pillow imageio matplotlib joblib scikit-learn==1.8.0
python src/predict_image.py data/real/r0a10fe29t.png
```

Replace the sample path with any image at least 512 pixels wide and tall. The [CLI](src/predict_image.py) analyzes the central 512 × 512 pixels without resizing and prints a label (`REAL` or `AI-GENERATED`) and a score.

## Results

The [evaluation notebook](notebooks/ml_evaluation.ipynb) compares feature groups using the same logistic regression and splits. Each photograph and its matching generated image stay together. After excluding 16 of 1,000 pairs with non-finite values, each split contains 689 training pairs and 295 test pairs.

| Features | Mean accuracy ± SD |
| --- | ---: |
| Grayscale baseline | 85.9% ± 0.7 pp |
| Spectral | 93.9% ± 1.0 pp |
| RGB | 98.6% ± 0.5 pp |
| NPR | 92.6% ± 0.6 pp |
| Baseline + spectral | 95.4% ± 0.6 pp |
| Baseline + spectral + RGB | **99.8% ± 0.2 pp** |
| Baseline + spectral + RGB + NPR | 99.6% ± 0.1 pp |

Values are notebook results across seeds 0–4. Standard deviations are in percentage points.

**Which model ships with the CLI?** The saved classifier uses spectral, RGB and NPR features and was fitted on all 984 eligible pairs. The 99.8% result belongs to a separate experiment that included the baseline and omitted NPR.

## Method

One useful signal comes from the repeating 2 × 2 grid in camera images. After Gaussian smoothing, we subtract the smoothed image from the original and group the residuals by row and column parity. The four groups have noticeably different variances in many RAISE photographs.

<p align="center">
  <img src="rgb_method/figures/box_lattice.png" width="340" alt="Green-channel lattice spread is higher in the real photographs than in the generated images.">
</p>

The plot shows green-channel **lattice spread**, computed as the range of the four variances divided by their mean.

| Feature group | Measurements |
| --- | --- |
| [Baseline](src/ml_pipeline.py) | Grayscale mean, standard deviation, Shannon entropy and mean squared gradient magnitude. |
| [Spectral](src/spectral.py) | Apply a Hann window to mean-centered grayscale values and normalize the 2D FFT power spectrum. Measure frequency-band energies, high-to-low energy ratio, log–log radial slope, fit residuals and Nyquist peaks. |
| [RGB](rgb_method/rgb.py) | Compare channel correlations before and after Gaussian filtering and subtraction. Measure residual statistics, lattice spread and Nyquist peaks per channel. |
| [Neighboring pixel relationships (NPR)](npr_method/npr.py) | In each non-overlapping 2 × 2 block, subtract the top-left pixel from its three neighbors. For each channel and direction, compute mean, variance, skewness, excess kurtosis and a normalized 16-bin histogram. |

The [pipeline](src/ml_pipeline.py) standardizes features using training-set statistics and fits L2-regularized logistic regression (`C=1`). Scores of 0.5 or higher receive the generated label.

### Limitations

Image source and class are confounded. The classifier may recognize camera processing specific to RAISE. Performance on other cameras, generators, JPEG compression and resized images remains untested. The score comes from one crop and has no independent calibration.

## Reproduce the experiments

The [feature tables](results/features) are included, so the original images are optional for evaluation.

```powershell
python -m pip install jupyterlab
python -m jupyterlab notebooks/ml_evaluation.ipynb
```

Run all cells to reproduce the comparisons. To process additional pairs, place identically named PNG files in `data/extended/raise/` and `data/extended/midjourney/`, then run `python -m src.ml_pipeline --workers 4`. This appends new rows and skips filenames already in `baseline.csv`. The CLI reuses the saved model until the model file is absent.

## Contributors

| Contributor | Contributions |
|---|---|
| [Yassine Khaldoun](https://github.com/yassinekhaldoun) | Preprocessing, spectral analysis, ML pipeline, evaluation and inference CLI |
| Samy Bouchentouf | Neighboring pixel relationships (NPR) and statistical analysis |
| Yassine Ben El Haj Yahya | RGB residual analysis, demosaicing features and visualization |
| Tayeb Benbrahim | Noise analysis and channel variance experiments |
