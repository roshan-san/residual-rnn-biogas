# residual-rnn-biogas

Forecasts how much biogas a full-scale municipal digester will produce over the next 24 hours,
from one year of minute-by-minute sensor data. A ridge regression makes the first guess and a
recurrent network (RNN or LSTM) learns to correct it from the last few days of sensor history.

Code for the paper *Residual Recurrent Neural Network-Based Biogas Prediction System for Municipal
Anaerobic Digestion* by Roshan Jeyaruban R, Akash Kumar K and Anbu Selvi G (Sathyabama Institute of
Science and Technology, Chennai). The paper is being prepared for submission to an IEEE conference
in 2027. Every number, test and figure in it is produced by the commands in this repository.

## Why

The Muscatine, Iowa water resource recovery facility turns sewage sludge and food-industry waste
into biogas. The gas goes to boilers, into storage, or to a flare once storage is full, so knowing
tomorrow's production lets the plant plan ahead. The plant published its SCADA data, and Schroer &
Just (2024) set a benchmark on it with a feed-forward network over hand-built lag features. This
project asks whether networks that read the raw sensor history do better, and tests every model,
the benchmark included, under the same protocol, which never lets a model see the test period.

## Model

![Res-RNN / Res-LSTM](assets/model.png)

- The recurrent cell reads hourly means of 13 sensors across a look-back window of 12 to 96 hours
  (the window length is tuned).
- Its output is added to a ridge forecast built from the benchmark's 36 inputs, so the network only
  has to learn what ridge gets wrong.
- The last layer starts at zero, so an untrained model returns the ridge forecast unchanged.
- On the training rows the ridge forecasts are made out of fold. Otherwise the network would learn
  to correct errors that are smaller than the ones it will meet on new data.

## Results

Test period: the last 20 % of the record (late December 2022 to February 2023). Each forecast is
the average of five training seeds. Errors are in m³/h.

| Model | Test RMSE | MAE | MAPE (%) | adj. R² |
|---|---:|---:|---:|---:|
| Persistence (last hour's flow) | 46.1 | 33.8 | 17.9 | 0.600 |
| Ridge regression | 36.0 | 27.0 | 13.9 | 0.756 |
| RNN | 38.1 | 29.3 | 14.7 | 0.726 |
| LSTM | 39.9 | 29.4 | 15.0 | 0.700 |
| **Res-RNN** (this work) | 35.8 | 26.9 | 14.0 | 0.759 |
| **Res-LSTM** (this work) | 36.3 | 26.6 | 13.7 | 0.751 |
| Schroer & Just MLP, retrained here | **34.6** | **25.6** | **13.4** | **0.774** |

- **The ridge base helps.** It cut the test RMSE of the plain RNN by 6 % and of the plain LSTM by 9 %.
- **It holds up when conditions change.** The test period is winter, and flows went above anything
  seen in training. Between the autumn validation months and the winter test months, the plain
  RNN's error grew 19 % and the plain LSTM's 29 %; Res-RNN's grew 8.5 % and Res-LSTM's 10.6 %.
- **The benchmark MLP is still the most accurate.** Res-LSTM trails it by 4.9 %, and a
  Diebold–Mariano test over 69 days finds that difference not significant (p = 0.11). Under this
  protocol the MLP matches its published accuracy.
- **Limits.** All data are from a single plant and cover under a year, so the test is one winter.

![Test-period forecasts](assets/test-predictions.png)

## How the models are compared

- A chronological train / validation / test split, with a 24-hour gap between periods so that no
  training target overlaps the next period.
- Scalers are fitted on training data only. Hyperparameters are chosen with Optuna (30 trials per
  model) on the validation period only.
- Each model is trained with five seeds, and each seed sees the test period exactly once.
- Diebold–Mariano tests on daily mean squared errors.
- Schroer & Just's MLP and preprocessing are rebuilt from their released code and run under the
  same rules.

**Built with** PyTorch, scikit-learn, Optuna, MLflow (local or Databricks), uv, tyro, and
Terraform for an optional AWS EC2 machine for the long runs.

## Setup

Requires [uv](https://docs.astral.sh/uv/); it installs Python 3.12 if needed.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv
git clone https://github.com/roshan-san/residual-rnn-biogas.git && cd residual-rnn-biogas
uv sync --extra cpu      # CPU only
uv sync --extra cu132    # or: NVIDIA GPU
uv run prepare_data.py   # builds data/processed/SCADA-FINAL.csv
```

`prepare_data.py` downloads the SCADA data and the Schroer & Just code from Zenodo, then runs their
`SCADA-pretreatment.ipynb` notebook (in its own environment with their package versions) to build the
same processed file they used.

Runs log to a local `mlflow.db` by default. To log to Databricks instead, copy `.env.example` to
`.env` and fill it in.

## Run

A quick smoke test before the long runs:

```bash
uv run biogas tune --name smoke --models rnn_ridge --n-trials 1 --max-epochs 2
uv run biogas evaluate --name smoke --models persistence rnn_ridge --seeds 1 --n-trials 1 --max-epochs 2
```

The full experiment:

```bash
uv run biogas evaluate --models persistence ridge sj_mlp
uv run biogas tune --models rnn_res rnn && uv run biogas evaluate --models rnn_res rnn
uv run biogas tune --models lstm_res lstm && uv run biogas evaluate --models lstm_res lstm
uv run biogas tune --models rnn_ridge && uv run biogas evaluate --models rnn_ridge
uv run biogas tune --models lstm_ridge && uv run biogas evaluate --models lstm_ridge
uv run biogas report
uv run figures.py
```

`uv run biogas <command> --help` lists the options.

## Outputs

- MLflow: every tuning trial and evaluation seed, with per-epoch curves. View local runs with
  `uv run mlflow ui`; on Databricks open the workspace (experiment `/Shared/residual-rnn-biogas-<name>`).
- `runs/<name>/`: the Optuna studies, the report (`summary.csv`, `significance.csv`) and the paper
  figures (`fig1_pipeline.png` to `fig4_test_predictions.png`). Figs. 3 and 4 are drawn from the
  evaluation runs in MLflow (per-epoch validation RMSE and `preds.npz`). Tuned hyperparameters:
  read them in MLflow.

Each seed is fitted on train (validation for early stopping) for the validation scores, then
refitted on train+validation for the same number of epochs for the test scores. Metrics
ending in `_ens` score the five-seed average forecast.

Test is evaluated once: fix every design choice on the validation split first, then run the full
experiment under a fresh `--name` and report every model.

Use a new `--name` (default `main`) whenever you re-run after changing the code, so old and new
results don't mix. With several machines, log to Databricks: `evaluate` reads the tuned
hyperparameters from MLflow, so a model can be tuned on one machine and evaluated on another.

## Layout

| Path | What it does |
|---|---|
| `prepare_data.py` | downloads the data and the S&J code, builds the processed file |
| `src/residual_rnn_biogas/data.py` | loads the processed file, chronological split, input windows |
| `src/residual_rnn_biogas/models.py` | all models and their `fit()` |
| `src/residual_rnn_biogas/tune.py` | Optuna search on the validation split |
| `src/residual_rnn_biogas/evaluate.py` | five seeds per model, refit on train+val, scores every split |
| `src/residual_rnn_biogas/report.py` | summary table and Diebold-Mariano tests |
| `figures.py` | the four paper figures |
| `assets/` | the two figures shown in this README |
| `infra/` | Terraform for one EC2 instance used for the long runs (optional) |

## Cloud runs (optional)

`infra/` starts one Ubuntu EC2 instance (`m7i-flex.large`, 30 GB disk) that you reach over SSH.
Put `ssh_cidrs` (and optionally `region`) in `infra/terraform.tfvars`, then run
`terraform init && terraform apply` in `infra/`. Set `instance_state = "stopped"` to stop the
instance when it is idle. Log its runs to Databricks so that `report` and `figures.py` can see them
from any machine.

## Data and references

- SCADA data: doi:10.25820/data.006715 (ODC-By 1.0)
- Schroer, H. W. & Just, C. L. (2024). ACS ES&T Engineering 4(3), 660-672.
  doi:10.1021/acsestengg.3c00435. Code: doi:10.5281/zenodo.8360096 (MIT)

## License

Code: MIT (see `LICENSE`). The data and the Schroer & Just code keep their own licenses (above).
