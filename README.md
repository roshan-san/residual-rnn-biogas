# residual-rnn-biogas

**Residual Recurrent Neural Network-Based Biogas Prediction System for Municipal Anaerobic Digestion** (Batch 84)

Residual recurrent networks (Res-RNN, Res-LSTM) for forecasting the next-24-h mean biogas flow
from minute-level SCADA data of the Muscatine, IA water resource recovery facility. Each learns a
correction to a ridge forecast (`*_ridge`, out-of-fold on the training rows). Compared with
persistence, ridge, plain RNN/LSTM, the same networks on a persistence base (`*_res`, ablation)
and the MLP of Schroer & Just (2024).

This is the code for the paper of the same title: its results, significance tests and figures
all come from the commands below.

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
