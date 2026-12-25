# Stress–strain equation discovery for aluminum 6061-T651

**Ming Wang** · UCLA · AI for Science · 2026

How much can we trust a stress–strain curve at a temperature left out of training?
I fit an empirical equation to tensile data at 20, 100, 150, 250 and 300°C, then tested it at 200°C.
The average normalized error rose from **0.108 to 0.139**, while coverage of the nominal 90% prediction interval fell from **86.6% to 36.0%**.

![Stress and residuals for the held-out 200°C observations, seed 0](transfer.png)

The orange points lie above the fitted curve through much of the strain range. The residual plot makes the systematic underprediction easier to see. The interval widens near the end of the curve, but misses many observations earlier on.

## Run the experiment

Use Python 3.11 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The default command verifies the three CSV checksums, recomputes scores from the archived predictions and checks the results against [the recorded metrics](results/metrics.json). All data are included.

```bash
python reproduce.py --refit --seed 0
python reproduce.py --refit
```

The first command fits one ensemble on CPU. The second fits all three. Both print scores and leave the archive untouched. To regenerate the figure, install Matplotlib with `python -m pip install matplotlib` and run `python plot.py`.

## Recorded test results

| Seed | Seen temperatures · NRMSE | Coverage | 200°C · NRMSE | Coverage |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.1042 | 88.07% | 0.1363 | 36.59% |
| 1 | 0.1031 | 88.21% | 0.1390 | 36.04% |
| 2 | 0.1170 | 83.63% | 0.1412 | 35.23% |

The two test sets contain 1,442 and 738 observations. NRMSE divides RMSE by the standard deviation of stress in the fitting set. Coverage is the fraction of observations inside the predicted interval. Seeds vary the bootstrap samples and optimization starts on a fixed split.

The original runs used Python 3.11 and NumPy 2.4.6 on Apple Silicon. A Linux refit with Python 3.12 and NumPy 2.3.5 gave 0.1354 NRMSE and 36.31% coverage at 200°C for seed 0. Small changes in fitted parameters are possible across environments. The table reports the original runs.

## How the model works

I compared a quadratic baseline, saturation and power-law terms, and a nonlinear equation with a temperature-dependent transition and late-strain decay. The development NRMSE fell from 0.390 for the quadratic to 0.075 for the selected equation. This repository focuses on the final nonlinear fit. The earlier model search is documented in the [research report](report.pdf).

1. **Fit.** Each of 12 bootstrap samples gets six initializations. The optimizer estimates decay first, freezes it, then fits the transition and plateau. Predictions average the fitted curves.
2. **Estimate local error.** A triangular window over scaled strain weights squared out-of-bag residuals. The local estimate shrinks toward the global error estimate.
3. **Calibrate.** On 217 reserved rows, the model divides absolute errors by predicted scales. The 197th smallest score sets the multiplier for the 90% intervals.
4. **Evaluate.** The model and calibration rule stay fixed for both tests. The held-out 200°C condition lies inside the training temperature range.

[config.json](config.json) records the final settings. Each line of [split.txt](split.txt) corresponds to a data row in train.csv, in order. Codes 0–3 denote fitting (1,298), development calibration (323), development evaluation (323) and final calibration (217). Only codes 0 and 3 enter the final refit.

## Data and limitations

The [LLM-SR benchmark](benchmark/README.md) uses scaled measurements from [Aakash, Connors and Shields (2019)](https://doi.org/10.17632/rd6jm9tyb6.1). The data attribution, CC BY 4.0 terms, release commit and upstream license are in [benchmark/](benchmark/). Original CSVs are unchanged.

The files lack specimen IDs and physical scaling constants. Nearby observations can be dependent. These results cannot establish coverage on independent specimens or identify physical elastic moduli.

## Project notes

I selected the experiments and evaluated the results. Claude and ChatGPT assisted with model implementations, debugging, experiments, figures and writing. This edition extracts the nonlinear model from the original project and adds a standalone NumPy evaluation script and figure. The archived predictions retain the three frozen runs only.
