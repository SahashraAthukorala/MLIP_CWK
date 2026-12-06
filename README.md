# TNR Train Delay Incident Prediction
This project predicts whether a train stop will cause an **avoidable delay incident**, so staff can act before it happens.

- 3 models compared: Logistic Regression, Random Forest, Gradient Boosting
- Best model: **Random Forest** (saved as version 1.0.0)
- Served through a **FastAPI** service and a **Streamlit** web app
- Experiments logged with **MLflow**, and the live model is monitored for data drift

---

## Folder structure

```
data/raw/            raw data (TNR_Data.csv)
data/processed/      train/test split (created by notebook 01)
notebooks/           01 data preparation, 02 model training, 03 production
src/                 project code used by the notebooks
app/api.py           FastAPI prediction service
app/streamlit_app.py web app (Predict + Model health pages)
tests/               automated tests (pytest)
models/              saved models
reports/             charts and result tables
logs/                every prediction made through the API
mlflow.db, mlruns/   MLflow experiment log
```

| Notebook | Covers |
|---|---|
| 01 Data preparation | Q1.1 – Q3.5 |
| 02 Model training | Q4.1 – Q4.6, Q5.1 – Q5.5 |
| 03 Production | Q5.6 – Q5.7 |

Task 6 (reflection) is in the PDF report.

---

## Requirements

- Python 3.12 or newer
- VS Code with the **Python** and **Jupyter** extensions
- About 2 GB of free disk space

---

## Setup (one time)

Open this folder in VS Code (**File → Open Folder**), then open a terminal and run:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
```

---

## How to run

### 1. Run the notebooks in order

Select the `.venv` kernel (top right), then click **Run All**.

| Notebook | Time | Expected output |
|---|---|---|
| 01_data_preparation | ~1 min | `Split saved to data\processed` |
| 02_model_training | ~10 min | `Live version (models/LATEST): 1.0.0` |
| 03_production | ~1 min | `Release gate passed: the model can be served.` |

To run notebooks 01 and 02 in one command instead:

```bash
python -m src.run_pipeline
```

### 2. Start the API and the web app

Use a separate terminal for each:

```bash
python -m uvicorn app.api:app --port 8000        # API
python -m streamlit run app/streamlit_app.py     # Web app
```

| Open | What you get |
|---|---|
| http://127.0.0.1:8000/docs | API docs: try `/health` and `/predict` |
| http://localhost:8501 | The web app |

**Web app pages**

- **Predict**: enter the journey, timing and passenger details to get the incident risk (low or high).
- **Model health**: model performance, monitoring over time, and drift in live predictions.

If the API is not running, the web app still works by loading the model file directly.

### 3. View experiments in MLflow (optional)

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://127.0.0.1:5000 and choose the experiment **tnr-incident-prediction**.

### 4. Run the tests

```bash
python -m pytest -v
```

Runs 6 tests. Run notebook 02 first.

**To stop a server:** press **Ctrl+C** in its terminal, or click the bin icon in the VS Code terminal panel.

---

## Key results

| | Result |
|---|---|
| Dataset | 99,998 rows, 14.6% incidents (79,998 train / 20,000 test) |
| CV PR-AUC | Logistic Regression 0.327 · Random Forest **0.391** · Gradient Boosting 0.382 |
| Test set (Random Forest) | PR-AUC 0.408 · ROC-AUC 0.771 |
| At threshold 0.31 | Recall 0.879 · Precision 0.216 |
| Expected cost | £3,216,250 (vs £7,305,000 with no alerts) |

Small differences in the last decimal are normal on another computer.

---

## Changing settings

All settings are in `src/config.py`. After changing anything that affects the model:

1. Set a new `MODEL_VERSION` (e.g. `"1.1.0"`)
2. Run notebook 02 again, then notebook 03
3. Restart the API

To go back to an earlier model: `from src import registry; registry.promote("1.0.0")`

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'src'` | Open the whole project folder in VS Code and run commands from it |
| `No module named pandas` (or similar) | Select the `.venv` kernel |
| "No prepared data found" | Run notebook 01 first |
| Cannot find `models/LATEST` | Run notebook 02 to the end |
| `address already in use` | An old server is still running. Stop it with Ctrl+C or close that terminal |
| Scripts are disabled when activating `.venv` (Windows) | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell |

---

