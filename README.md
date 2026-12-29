# Reproducing data in "Predictive modeling of ICU-AW inflammatory factors based on machine learning" with a random number generator

**Summary**

- All 100 dots of Supplementary Figure 1 ("Residuals vs Predicted Values", Supplementary Material 1) are reproduced on both axes, to within 0.001 axis units, by a short R recipe: `set.seed(123); x <- rnorm(100); y <- 2*x + rnorm(100); model <- lm(y ~ x)`, plotting `fitted(model)` against `residuals(model)`. `python replay.py` reproduces all 200 coordinates.
- The x positions are draws 0–99 of the stream (through the fitted line); the y positions are the regression residuals, made from draws 100–199 and draws 0–99.
- The supplement presents the plot as "Supplementary Figure 1 Residuals vs Predicted Values Plot", next to tables of the study's model performance. Neither the article nor the supplement says it is simulated or illustrative; the article never refers to it.
- The figure has 100 dots with residuals up to 3.29, while the study has 527 patients (369 training, 158 test) and a yes/no outcome (ICU-acquired weakness).

## Paper

Guo Y, Shan W, Xiang J. "Predictive modeling of ICU-AW inflammatory factors based on machine learning". *BMC Neurology* 2024; 24: 483.
DOI: [10.1186/s12883-024-03981-w](https://doi.org/10.1186/s12883-024-03981-w) · Europe PMC: [PMC11658462](https://europepmc.org/article/PMC/PMC11658462)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## How to reproduce

1. **Find the published values.** Open the article at [doi.org/10.1186/s12883-024-03981-w](https://doi.org/10.1186/s12883-024-03981-w), go to "Supplementary Information" and download "Supplementary Material 1" (file `12883_2024_3981_MOESM1_ESM.pdf`; also listed under Supplementary files at [Europe PMC, PMC11658462](https://europepmc.org/article/PMC/PMC11658462)). Page 1, "Supplementary Figure 1 Residuals vs Predicted Values Plot": the 100 black dots, x axis "Predicted Values", y axis "Residuals". The dots are vector graphics, so their positions can be read exactly. `BMC-Neurology-2024-PMC11658462-10.1186--s12883-024-03981-w-residuals-vs-predicted-plot.csv` in this repository lists them in drawing order (PDF coordinates and axis values), as read by `extract_figure_points.py`.
2. **Get the code.**
   ```
   git clone https://github.com/Metascience-Observatory-Reproductions/BMC-Neurology-2024-PMC11658462-10.1186--s12883-024-03981-w-residuals-vs-predicted-plot.git
   cd BMC-Neurology-2024-PMC11658462-10.1186--s12883-024-03981-w-residuals-vs-predicted-plot
   ```
3. **Install.** Python 3, then:
   ```
   pip install -r requirements.txt
   ```
   `replay.py` needs only NumPy: it contains R's default generator (Mersenne Twister with R's `set.seed` scrambling, and R's inversion `rnorm`) written out in NumPy. For the R check, install R (base R only).
4. **Run the replay.**
   ```
   python replay.py
   ```
   ```
   Predicted Values (x): 100 of 100 dots within 0.002 of fitted(lm(y ~ x)); largest |diff| 0.00094
   Residuals (y):        100 of 100 dots within 0.002 of residuals(lm(y ~ x)); largest |diff| 0.00060

   200 of 200 dot coordinates (100 dots, both axes) of Supplementary Figure 1 within 0.002 axis units of set.seed(123) rnorm() and lm()
   ```
   Success is the last line `200 of 200 ...` and exit status 0. It writes `compare.csv` (published, generated and diff for both coordinates of every dot).
5. **Check it by hand, without this repository's code.** In a plain R session:
   ```r
   set.seed(123); x <- rnorm(100); y <- 2*x + rnorm(100); m <- lm(y ~ x)
   print(round(cbind(fitted = fitted(m), residual = residuals(m))[1:4, ], 4))
   ```
   ```
      fitted residual
   1 -1.1943  -0.6370
   2 -0.5511   0.3476
   3  2.9328  -0.0621
   4  0.0345  -0.2410
   ```
   These are the first four dots the PDF draws (read off its axes): (−1.1947, −0.6368), (−0.5509, 0.3477), (2.9323, −0.0622) and (0.0341, −0.2408). For example, dot 3 is the right-most dot near the red zero line, at x = 2.93.
6. **R.** `Rscript replay.R` uses R's own `rnorm` and `lm` and ends with the same line: `200 of 200 dot coordinates (100 dots, both axes) of Supplementary Figure 1 within 0.002 axis units of set.seed(123) rnorm() and lm()`.

## Figure

Supplementary Material 1 (a 3-page PDF) holds "Supplementary Figure 1 Residuals vs Predicted Values Plot", then "Supplementary Table 1 Comparison of Model Performance between the Current Study and Previous Research", the interleukin reference values and the performance tables of the study's LR, RF and XGB models (Supplementary Tables 3–6). The figure is a ggplot-style scatter plot titled "Residuals vs Predicted Values" with a red dashed line at zero; it has no further caption or legend.

What the paper says:

- The article does not mention Supplementary Figure 1. It cites only Supplementary Tables 2–6, for example "The following values were observed in the training dataset, which included inflammatory factors: 97.8% AUC for the RF model; 94.8% AUC for the XGB model; and 78.5% AUC for the LR model (Supplementary Table 3)" (Results, Model performance).
- The study: "a total of 527 patients were selected for this study, with 369 in the modeling group and 158 in the validation group" (Methods, Sample size); "The dataset (n = 527) was randomly divided into training and test sets at a 7:3 ratio" (Results, Patient characteristics). The outcome is ICU-acquired weakness, present or absent; the models are logistic regression, random forest and XGBoost.
- Software: "Data analysis was conducted using R version 4.3.2 by the R Development Core Team" (Statistical analysis).
- The only random steps named are the data split and "We optimized model performance by tuning the hyperparameters using grid and random searches" (Statistical analysis). No sentence describes simulated, synthetic or illustrative values.
- Data availability: "All relevant data are described within the paper. Deidentified data can be requested. Data can be requested by all interested researchers, who can be contacted via the corresponding author." No code is linked.

## Finding

```r
# Supplementary Figure 1, "Residuals vs Predicted Values"
set.seed(123)
x <- rnorm(100)              # draws 0-99
y <- 2 * x + rnorm(100)      # draws 100-199 are the noise
model <- lm(y ~ x)           # ordinary least squares, y on x
predicted <- fitted(model)   # x axis, "Predicted Values" (= -0.1028 + 1.9475 * x)
resid <- residuals(model)    # y axis, "Residuals"
fig_s1 <- data.frame(predicted, resid)   # one row per dot, in drawing order
```

- **Distributions.** `x` is 100 standard normals, `y` adds a second 100 with slope 2 and intercept 0. The plotted predicted values run from −4.600 to 4.157, the residuals from −1.907 to 3.290.
- **Stream positions.** Dot *k* (drawing order) uses draw *k* − 1 for x and draw 99 + *k* for the noise. All 200 draws are used; there are no gaps.
- **Derived values.** Both axes are derived: the fitted values are an affine map of `x`, and the residuals combine both blocks. Fitting the plotted dots without assuming the recipe gives a slope of 2 (1.9999) and an intercept of 0 (0.0001) for `y` (`checks.py`, item 2).
- **Tolerance.** A dot position has no printed digits. The figure's own tick marks deviate from a straight-line calibration by up to 0.032 pt, i.e. 0.0008 units on the x axis. `replay.py` therefore accepts a dot within 0.002 axis units (0.08 pt on the x axis, under 5% of the 3.2 pt dot); the largest difference is 0.00094.
- The paper does not say that the figure was simulated.

Running and checking it: see "How to reproduce".

## Published vs generated values

First four, middle and last two dots (`compare.csv` has all 100). `published` is the dot read off the figure's axes; `generated` is the R recipe's exact value, shown to 5 decimals.

<table>
<tr><th rowspan="2">dot</th><th rowspan="2">draws (x / noise)</th><th colspan="3">Predicted Values</th><th colspan="3">Residuals</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>1</td><td>0 / 100</td><td>-1.19468</td><td>-1.19435</td><td>-3.35e-04</td><td>-0.63681</td><td>-0.63701</td><td>2.03e-04</td></tr>
<tr><td>2</td><td>1 / 101</td><td>-0.55085</td><td>-0.55108</td><td>2.30e-04</td><td>0.34768</td><td>0.34761</td><td>7.10e-05</td></tr>
<tr><td>3</td><td>2 / 102</td><td>2.93234</td><td>2.93283</td><td>-4.86e-04</td><td>-0.06223</td><td>-0.06210</td><td>-1.29e-04</td></tr>
<tr><td>4</td><td>3 / 103</td><td>0.03413</td><td>0.03451</td><td>-3.84e-04</td><td>-0.24075</td><td>-0.24104</td><td>2.90e-04</td></tr>
<tr><td>50</td><td>49 / 149</td><td>-0.26489</td><td>-0.26517</td><td>2.77e-04</td><td>-1.18845</td><td>-1.18860</td><td>1.52e-04</td></tr>
<tr><td>99</td><td>98 / 198</td><td>-0.56175</td><td>-0.56184</td><td>8.62e-05</td><td>-0.52042</td><td>-0.52073</td><td>3.10e-04</td></tr>
<tr><td>100</td><td>99 / 199</td><td>-2.10203</td><td>-2.10179</td><td>-2.43e-04</td><td>-1.13693</td><td>-1.13653</td><td>-3.95e-04</td></tr>
</table>

## Figure overlays

Red ring: a published dot the generator reproduces; black `+`: the generated value (fitted, residual), placed with the figure's own tick calibration; grey ring: a dot that is not reproduced (none here). The licence (CC BY-NC-ND 4.0) does not allow sharing adapted material, so the markers are drawn on a replot of the measured dot positions and tick marks, next to the unmodified figure, rather than on the figure itself.

![Figure S1: 100 of 100 points reproduced](overlays/figure_S1_overlay.png)
Supplementary Figure 1 of Guo et al. 2024 (CC BY-NC-ND 4.0), unmodified (left), and replotted from its measured dot positions with markers added (right).

## Supporting observations (`python checks.py`)

1. **Reading the PDF.** 100 filled dots in the plotting panel; axes calibrated from 4 x ticks and 6 y ticks, largest tick residual 0.0315 pt.
2. **Unconstrained fits.** Predicted Values against draws 0–99: −0.10274 + 1.94739 z, largest misfit 0.00079. Residuals against draws 0–99 and 100–199: 0.10280 + 0.05248 z[0:100] + 1.00003 z[100:200], largest misfit 0.00054. These are the coefficients `lm()` gives when y = 2x + noise (k = 1.9999, c = 0.0001).
3. **Controls.** Predicted Values correlate with 100 consecutive draws at |r| = 1.0000000 at start 0; the highest at any other start 1–3000 is 0.377. Residuals: 0.9988 with draws 100–199, at most 0.425 elsewhere.
4. **What the dots show.** The plotted residuals have mean 0.00000 and correlation −0.00000 with the predicted values, as least-squares residuals do. 26 of 100 residuals exceed 1 in absolute value; the response residual (0/1 outcome minus a predicted probability) of a model of ICU-AW yes/no lies between −1 and 1. The figure has 100 dots; the study's sets have 369 and 158 patients.
5. **The screen's replay kit.** All 48 values of the kit's 4 blocks are x coordinates (in pt) of dots extracted here.

`screen/` holds an independent `rngdetect screen` (CPU, default matchers, all indexed generators and seeds) of the two plotted columns: one hit, Predicted Values, R `set.seed(123)` normals, stream position 0, all 100 values; no hit on Residuals, which mix two blocks of draws.

## Not explained

- **Nothing in the figure is left unreproduced.** All 100 dots match on both axes.
- **Residual differences up to 0.00094 axis units.** They are of the size of the figure's tick-spacing irregularity (item 1) and are probably a property of the PDF export; this was not verified.
- **Which model the figure was meant to show.** The paper's models predict a yes/no outcome in 369 or 158 patients; the figure shows 100 continuous residuals of a straight-line fit. How the plot came to be in the supplement is not stated.

## Technical notes

- R's default `rnorm` (inversion) uses two 32-bit uniforms per normal; the detector labels the stream `r_mt:normal:even`, seed 123. `replay.py` writes R's generator out in NumPy; `replay.R` uses R itself.
- The screen's replay kit (`rngdetect_replay_kit/`, "Generator details" below) lists 48 x coordinates in pt, in 4 blocks at stream positions 2–16, 60–71 and 86–97 (two overlapping blocks). It compares them with a float32-sized tolerance (about 4e-8 pt), which a plotted position cannot meet, so it reports "0 of 45 claimed values reproduced (40 more within the screen's fit tolerance)". Its fitted map, about 313.14 + 77.93 z pt, is the fitted line −0.1027 + 1.9474 z in axis units. This repository converts the dots to axis units, covers all 100 dots and both axes, and uses the explicit tolerance above.

## Open checks

- No earlier version (preprint, thesis or conference abstract) of the work was looked for beyond the article and its supplement; the trial registration is ChiCTR2300077968.
- The authors' analysis script would show where the plot was made. The paper links no code.

## Status

- Found with `rngdetect` version 0.6.1 (PMC Open Access supplementary-file screen, 2026-12-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Supplementary Material 1 (12883_2024_3981_MOESM1_ESM.pdf) [page 1], x axis | — (R's generator) | R: `set.seed(123)`, then `rnorm(17, 313.1398716597818, 77.94038866112952)` | 2–16 | 0 of 14 |
| F1B2 | Supplementary Material 1 (12883_2024_3981_MOESM1_ESM.pdf) [page 1], x axis | — (R's generator) | R: `set.seed(123)`, then `rnorm(72, 313.15443696435784, 77.93610443736159)` | 60–71 | 0 of 11 |
| F1B3 | Supplementary Material 1 (12883_2024_3981_MOESM1_ESM.pdf) [page 1], x axis | — (R's generator) | R: `set.seed(123)`, then `rnorm(98, 313.14412722835993, 77.93246703624853)` | 86–97 | 0 of 11 |
| F1B4 | Supplementary Material 1 (12883_2024_3981_MOESM1_ESM.pdf) [page 1], x axis | — (R's generator) | R: `set.seed(123)`, then `rnorm(95, 313.14412722835993, 77.93246703624853)` | 86–94 | 0 of 9 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py` and `replay.R`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `BMC-Neurology-2024-PMC11658462-10.1186--s12883-024-03981-w-residuals-vs-predicted-plot.csv` | the 100 dots of Supplementary Figure 1: drawing order, PDF x and y (pt), Predicted Values, Residuals |
| `axes.csv` | tick marks used for the calibration, with their residuals |
| `extract_figure_points.py` | reads the dots and ticks from `sources/12883_2024_3981_MOESM1_ESM.pdf` (PyMuPDF) |
| `replay.py`, `replay.R` | regenerate the 100 dots (NumPy only; R); `replay.py` writes `compare.csv` |
| `compare.csv` | published, generated (exact) and diff for both coordinates of each dot, with its stream positions |
| `checks.py` | the supporting observations |
| `make_overlays.py`, `overlays/` | the figure comparison above (needs the supplementary PDF in `sources/`) |
| `fetch_sources.py` | downloads the published PDF that the figure scripts read into `sources/` (public PMC Open Access copy, SHA-256 checked); the scripts call it themselves |
| `screen/` | input and output of the independent `rngdetect screen` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.R`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
Rscript replay.R
python extract_figure_points.py   # first downloads what it reads into sources/ (fetch_sources.py)
python make_overlays.py   # first downloads what it reads into sources/ (fetch_sources.py)
cd rngdetect_replay_kit && python replay.py && Rscript replay.R
```

**Funding stated** (Funding). "The study was supported by the National Key Research and Development Program of the Ministry of Science and Technology of the People’s Republic of China (No. 2020YFC2006604)."
