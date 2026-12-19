# F1 Race Result Predictor

An end-to-end Formula 1 race result prediction portfolio project.

## Current milestone: Phase 1 — project setup and data ingestion

### Stack
- Python 3.11+
- requests, pandas
- scikit-learn (later milestone)
- SQLite (later milestone)
- Streamlit + Plotly (later milestone)

### Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Download historical data

```bash
python -m src.ingest --start-year 2018 --end-year 2026
```

Raw CSV files are saved in `data/raw/`.

### Important modeling rule
Only features that would be available before a race may be used to predict its result.
Race finishing positions, points earned in the target race, fastest laps from the target race,
and post-race status must never enter the model features.

## Planned milestones
1. Project setup and data ingestion
2. ETL, validation, and relational data model
3. Exploratory data analysis
4. Leakage-safe feature engineering
5. Baseline and advanced ML models
6. Time-based evaluation and error analysis
7. Streamlit dashboard
8. Deployment, tests, and portfolio documentation

## Data source
Jolpica F1 API, an open-source successor to Ergast:
https://github.com/jolpica/jolpica-f1
