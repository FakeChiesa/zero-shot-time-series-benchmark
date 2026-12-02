# Zero-shot time-series benchmark for river-flow forecasting

[![DOI](https://zenodo.org/badge/github/1475834316.svg)](https://doi.org/10.5281/zenodo.24759733)

This repository contains a CPU-ready, 48-hour river-discharge forecasting
benchmark. It compares an autoregressive model with exogenous rainfall (ARX),
zero-shot TimesFM and Chronos forecasts, and an AutoGluon Chronos model with a
CatBoost covariate regressor.

Archived release DOI: `10.5281/zenodo.24759733`  
Companion preprint DOI: `10.5281/zenodo.24760146`

## Setup

Use Python 3.10 or newer. From the repository root, install the dependencies:

```bash
python -m venv .venv
# Activate the environment (Windows: .venv\Scripts\activate)
python -m pip install -r requirements.txt
```

The pretrained TimesFM and Chronos checkpoints are downloaded on first use.
They run on CPU; no API key is required. The initial model download and the
AutoGluon fit can take several minutes.

## Data

The two committed example files in `data/` contain matching hourly timestamps
and 1,500 rows:

- `sample_rainfall.csv`: `time` plus one rainfall station column (`Sieg`).
- `sample_discharge.csv`: `time` plus the target discharge column (`lobith_q`).

Both files use ISO-formatted timestamps. Missing values are not permitted in
the selected sample columns. The benchmark reserves the final 48 hours as the
test horizon and trains on the preceding observations. For this reproducible
comparison, observed rainfall during the 48-hour test horizon is supplied to
ARX and the covariate-regressor model; this is a known-covariate evaluation,
not an operational rainfall forecast.

Raw input data are intentionally not tracked. This versioned benchmark release
is archived on Zenodo at `10.5281/zenodo.24759733`, and the companion paper
is archived at `10.5281/zenodo.24760146`. To create or replace the sample from
your own full CSV files, run:

```bash
python scripts/make_sample_data.py --rainfall-file PATH_TO_RAINFALL.csv --discharge-file PATH_TO_DISCHARGE.csv
```

The script selects the requested number of consecutive, overlapping hourly
rows, checks that the chosen columns are complete, and writes only the two
sample CSVs. Use `--help` to select a different target, rainfall station, or
sample size.

## Run

From the repository root:

```bash
python main.py --quick-test
```

This evaluates one 48-hour forecast from each configured model, prints MAE,
RMSE, and NSE, and explicitly assigns CPU execution to the deep-learning and
AutoGluon models.
