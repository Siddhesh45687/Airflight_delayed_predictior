# AeroPredict AI – System & ML Pipeline Architecture

## 1. Architectural Overview

AeroPredict AI follows a layered, modular Python architecture separating data ingestion/validation, leakage-safe feature engineering, model experimentation & evaluation, SHAP explainability, SQLite persistence, MLOps drift monitoring, and the 10-page Streamlit operations interface.

```text
+-------------------------------------------------------------------------+
|                    Streamlit Operations Control Center                   |
|   (app.py -> 10 Modular Pages in src/ui/pages/ + Custom Navy/White CSS) |
+------------------------------------+------------------------------------+
                                     |
         +---------------------------+---------------------------+
         |                           |                           |
         v                           v                           v
+------------------+      +--------------------+      +--------------------+
|  EDA & Analytics |      | FlightDelayPredictor|      |  MLOps & SQLite    |
|  src/eda/        |      | src/inference/      |      |  src/database/     |
|  visualizations  |      | predictor.py        |      |  src/monitoring/   |
+--------+---------+      +---------+----------+      +---------+----------+
         |                          |                           |
         |                +---------+----------+                |
         |                |  Feature Pipeline  |                |
         |                |  src/features/     |                |
         |                |  engineering.py    |                |
         |                +---------+----------+                |
         |                          |                           |
         v                          v                           v
+-------------------------------------------------------------------------+
|   Data Layer (src/data/: loader.py, validator.py, profiler.py)          |
|   ML Training & Explainability (src/models/: train.py, evaluate.py,     |
|                                 explain.py)                             |
+-------------------------------------------------------------------------+
```

## 2. Leakage Prevention & Data Contracts

1. **Post-Departure Target Proxy Exclusion**: `Departure_Delay` is strictly stripped in `sanitize_model_inputs()` and excluded from `FeatureEngineer` and `ColumnTransformer`. Inference validation (`DatasetValidator.validate_inference_dataframe`) flags and ignores `Departure_Delay` or `Delay_Target` if accidentally present in uploaded CSVs.
2. **Identifier Exclusion**: `Flight_Number` (50,854 unique IDs across 150,000 rows; 1:1 airline prefix mapping) is treated strictly as a tracking identifier rather than a model feature.
3. **Train-Only State Fitting**: `FeatureEngineer` learns `Route_Frequency`, `Origin_Traffic_Share`, and `Destination_Traffic_Share` exclusively during `.fit(X_train)` without target access; `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` also fit only on training folds.
4. **Validation Strategy**:
   - Chronological 20% **Temporal Holdout** (`30,000` flights) reserves future dates from training.
   - Development data (`120,000` flights) undergoes an 80/20 **Stratified Split** (`96,000` train / `24,000` stratified test) plus **5-Fold Stratified Cross-Validation** with per-fold preprocessing fitting.
   - Subgroup generalization compares **Metro Hubs (>=5,000 departures)** vs **Regional Airports (<5,000 departures)**.

## 3. Persistence & Artifact Lineage

- **Trained Bundle (`artifacts/models/model_bundle.joblib`)**: Contains fitted `preprocessor`, winning `model`, `feature_names`, SHAP `background_X`, `reference_df`, and `metadata`.
- **Metadata (`artifacts/models/model_metadata.json`)**: Records SHA-256 dataset checksum, model version, optimal decision threshold, hyperparameters, evaluation metrics, and default baseline statistics.
- **SQLite (`data/aeropredict.db`)**:
  - `prediction_history`: Logs predictions (`predicted_delay`, `delay_probability`, `risk_category`, `model_version`) separately from post-departure `actual_outcome`.
  - `model_registry`: Tracks model versions, evaluation snapshots, and active path.
