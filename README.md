# AeroPredict AI – Indian Flight Delay Prediction & Intelligent Aviation Analytics System

**AeroPredict AI** is an end-to-end, production-structured machine learning and aviation analytics platform built on the Indian domestic flight delay dataset (`data/raw/india_flight_delay_model_input.csv`, 150,000 flights across 23 columns from 2023-01-01 to 2025-12-30).

---

## Key Capabilities

- **Leakage-Safe Data Validation & Profiling (`src/data/`)**: Automated schema checks, data type verification, missing-value & IQR outlier summaries, target-proxy audit (`Delay_Target` vs. post-departure `Departure_Delay`), and identifier audit (`Flight_Number`).
- **20-Chart Exploratory Data Analysis (`src/eda/`, `notebooks/01_eda_indian_flight_delays.ipynb`)**: Interactive Plotly charts and static Matplotlib/Seaborn summaries persisted in `artifacts/eda/`.
- **Reusable Feature Engineering & Preprocessing (`src/features/engineering.py`)**: Cyclical time encodings, Indian meteorological seasonal indicators, composite `Weather_Severity`, congestion/visibility/inbound-delay tiers, and training-only `Route_Frequency` and airport traffic shares wrapped inside a single `scikit-learn` `Pipeline`.
- **Multi-Algorithm Model Experimentation (`src/models/train.py`)**: Compares **Logistic Regression**, **Decision Tree**, **Random Forest**, **Gradient Boosting**, **XGBoost (Optuna)**, and **LightGBM (Optuna)** using 5-fold leakage-free Stratified CV, a 24,000-flight Stratified Holdout, and a 30,000-flight Chronological Temporal Holdout (`2025-05-24` to `2025-12-30`).
- **Imbalance-Aware Evaluation & Calibration (`src/models/evaluate.py`)**: Reports ROC-AUC, PR-AUC (both Delayed=1 and minority On-Time=0 classes), Balanced Accuracy, MCC, Brier Score, confusion matrices, calibration reliability curves, learning curves, and Metro Hub vs. Regional airport generalization.
- **SHAP Explainability (`src/models/explain.py`)**: Global TreeExplainer SHAP summary/dependence plots, Permutation Feature Importance, and per-flight local waterfall attributions grouped into Weather, Airport Congestion, and Previous Operational Delays.
- **Prediction Engine & SQLite Persistence (`src/inference/predictor.py`, `src/database/db_manager.py`)**: Single-flight and batch CSV scoring with configurable threshold, risk stratification, explicit estimated-field tagging, and SQLite persistence (`prediction_history`, `model_registry`).
- **MLOps Drift & Outcome Monitoring (`src/monitoring/mlops.py`)**: Population Stability Index (PSI), KS tests, category Total Variation Distance, and realized performance evaluation with strict minimum sample-size guards.
- **10-Page Streamlit Operations Control Center (`app.py`, `src/ui/pages/`)**: Navy-and-white aviation dashboard covering Executive Overview, Live & Batch Prediction, Flight Analytics, Airport Intelligence, Airline Intelligence, Weather Impact, Model Intelligence, Prediction History, Data Explorer, and Settings.

---

## Observed Model Performance Summary

- **Dataset Target Distribution**: `129,925` Delayed (`86.62%`) vs. `20,075` On-Time (`13.38%`) flights.
- **Selected Model**: `LightGBM` (`LGBMClassifier`, `v1.0.0`, out-of-fold optimal threshold = `0.75`)
  - **5-Fold CV ROC-AUC**: `0.8616 ± 0.0047`
  - **Stratified Test Set (`n = 24,000`)**: ROC-AUC = `0.8647` | PR-AUC (Delayed) = `0.9605` | PR-AUC (On-Time minority) = `0.7807` | Balanced Accuracy = `0.8560` | MCC = `0.7662` | Brier Score = `0.0431`
  - **Temporal Holdout (`n = 30,000`)**: ROC-AUC = `0.8669` | PR-AUC (Delayed) = `0.9596` | Balanced Accuracy = `0.8600` | MCC = `0.7704` | Brier Score = `0.0432`
  - **Airport-Tier Generalization (Temporal Holdout)**:
    - Metro Hubs (`>= 5,000` flights, `n = 24,395`): ROC-AUC = `0.7426`, Balanced Accuracy = `0.7386`
    - Regional Airports (`< 5,000` flights, `n = 5,605`): ROC-AUC = `0.9559`, Balanced Accuracy = `0.9329`

See [Model Comparison Report](docs/model_comparison_report.md) and [Detailed Model Evaluation Report](docs/model_evaluation_report.md) for full breakdowns across all 6 algorithms.

---

## Project Structure

```text
aeropredict_ai/
├── .streamlit/config.toml
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   ├── raw/india_flight_delay_model_input.csv
│   └── processed/reference_sample.csv
├── notebooks/
│   └── 01_eda_indian_flight_delays.ipynb
├── artifacts/
│   ├── dataset_profile.json / .md
│   ├── eda/                     # 20 interactive HTML plots + summary PNGs
│   ├── models/                  # model_bundle.joblib, best_model.joblib, preprocessor, metadata
│   ├── evaluation/              # comparison CSV/JSON, ROC/PR/CM/calibration/SHAP plots
│   └── samples/                 # sample single & batch prediction outputs
├── docs/
│   ├── architecture.md
│   ├── deployment_guide.md
│   ├── model_comparison_report.md
│   └── model_evaluation_report.md
├── src/
│   ├── config/
│   ├── data/
│   ├── eda/
│   ├── features/
│   ├── models/
│   ├── inference/
│   ├── database/
│   ├── monitoring/
│   ├── utils/
│   └── ui/
└── tests/
```

---

## Quickstart

Create and activate a Python 3.11+ virtual environment:

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Run dataset validation & profiling:
```bash
python -m src.data.profiler
```

Generate all EDA artifacts:
```bash
python -m src.eda.visualizations
```

Train, tune, evaluate, and save models:
```bash
python -m src.models.train
```

Run automated tests:
```bash
pytest -q
```

Launch Streamlit dashboard:
```bash
streamlit run app.py
```

---

## Methodological & Leakage Safeguards

- `Departure_Delay` is strictly excluded from training and inference because it is observed post-departure.
- `Flight_Number` is excluded as a high-cardinality carrier identifier (`50,854` unique IDs).
- `Previous_Flight_Delay_Minutes` and `Turnaround_Risk_Index` reflect short-horizon dispatch telemetry (`T-3h` to `T-45m`); the prediction UI provides explicit estimation flags when forecasting further in advance.
- Historical dataset correlations and SHAP feature attributions describe statistical associations within the benchmark dataset and do not constitute causal proof or live airline/DGCA feed guarantees.
