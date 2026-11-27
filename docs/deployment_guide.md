# AeroPredict AI – Deployment Guide

## 1. Local Development & Execution

### Prerequisites
- Python 3.11+ (verified on Python 3.12)
- Raw dataset placed at `data/raw/india_flight_delay_model_input.csv`

### Environment Setup

```bash
python -m venv venv
```

**Windows:**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Copy environment defaults (optional):
```bash
cp .env.example .env
```

### Run Pipeline Phases

1. **Dataset Validation & Automated Profiling:**
   ```bash
   python -m src.data.profiler
   ```
2. **Exploratory Data Analysis (20 Interactive Charts + Summaries):**
   ```bash
   python -m src.eda.visualizations
   ```
3. **Train, Tune, Evaluate & Explain Models:**
   ```bash
   python -m src.models.train
   ```
4. **Run Automated Test Suite:**
   ```bash
   pytest -q
   ```
5. **Launch Streamlit Dashboard:**
   ```bash
   streamlit run app.py
   ```

## 2. Streamlit Community Cloud Deployment

1. Push the repository to GitHub (ensuring `app.py`, `requirements.txt`, `.streamlit/config.toml`, `src/`, `artifacts/models/`, `artifacts/evaluation/`, and `data/raw/india_flight_delay_model_input.csv`—or Git LFS if dataset/model files exceed standard limits—are tracked).
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing to:
   - **Repository**: `<your-username>/aeropredict-ai`
   - **Branch**: `main`
   - **Main file path**: `app.py`
3. Verify Python version (`3.11` or `3.12`) in Advanced Settings.
4. Note on SQLite persistence in ephemeral cloud containers: SQLite writes to `data/aeropredict.db` within the container instance lifecycle; for multi-user persistent cloud storage, point `AEROPREDICT_DB_PATH` or extend `DatabaseManager` to an external managed database.
5. Do not store private keys or credentials in `.env` or commit them to Git.
