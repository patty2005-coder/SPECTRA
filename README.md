# SPECTRA
Smart Platform for Educational Prediction & Result Analytics — a student academic analytics and machine learning research prototype.

## Live Demo
- **GitHub Pages Demo:** https://patty2005-coder.github.io/SPECTRA/ (static client-side dashboard and exported Gradient Boosting model built from `sample_data.csv` in `docs/`).

## Features
- Flask landing page and responsive dashboard with total records, average exam score, GPA, attendance and study hours.
- Exam score distribution and study-hours-versus-marks scatter plot for the first 100 valid records.
- Gradient Boosting regression, holdout MAE and R², GPA-only baseline, feature importance and input range checks.
- Prediction form and JSON API.

## Run locally (Python 3.11 or 3.12)
```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python app.py
```
Open http://127.0.0.1:5000. Chart.js loads from a CDN and requires internet access.

## Dataset
Place your own `dataset.csv` in the project root before training. Required numeric columns: `attendance_percentage`, `previous_gpa`, `study_hours_per_day`, `exam_score`. One row represents one record; unique student counts are not inferred. Missing, nonnumeric and out-of-range rows are excluded. Default GPA and exam scales are 0–10; for exam marks out of 100 run `export SPECTRA_SCORE_MAX=100` before training and starting Flask. Set `SPECTRA_GPA_MAX` if GPA uses another scale. If no dataset is supplied, the included 500-row synthetic sample is used, and its metrics are demonstration only. No original 80,000-row dataset or trained model is included. Retrain in the same Python environment used to serve the model; no scaler is required for this tree-based model. Only load trusted model files. Use `python -m pip freeze > requirements-lock.txt` to record your tested environment.

## API
- GET `/api/health`
- GET `/api/summary`
- POST `/api/predict`
```bash
curl -X POST http://127.0.0.1:5000/api/predict -H 'Content-Type: application/json' -d '{"attendance_percentage":85,"previous_gpa":7.5,"study_hours_per_day":3}'
```
## Tests
`python -m unittest discover -s tests` (train first).

## Architecture
Browser → Flask/Jinja → pandas CSV analytics or scikit-learn model → HTML/JSON. This standalone version consolidates the earlier FastAPI and Flask prototypes; PostgreSQL, authentication, and separate FastAPI services are not included.

## Limitations
Score bands use illustrative thresholds of 50% and 70% of the configured maximum, not calibrated risk probabilities or institutional rules. Predictions are not suitable for high-stakes decisions. Correlation and feature importance do not prove causality or leakage. Validate using real historical data and appropriate student/time-based splits if records repeat. No arbitrary attendance grade cap is applied. The demo is for local use and has no access control. Do not publish private student data or secrets; dataset and model artifacts are gitignored.

## Research background
Al-Din, M. S. N., & Al Abdulqader, H. A. (2024). Students’ Academic Performance Prediction Using Educational Data Mining and Machine Learning: A Systematic Review. IJRISS, 8(8), 1264–1291. https://doi.org/10.47772/IJRISS.2024.808095
