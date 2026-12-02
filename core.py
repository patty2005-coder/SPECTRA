import os
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parent
DATA = Path(os.getenv('SPECTRA_DATA', ROOT / 'dataset.csv'))
MODEL = Path(os.getenv('SPECTRA_MODEL', ROOT / 'model.pkl'))
FEATURES = ['attendance_percentage', 'previous_gpa', 'study_hours_per_day']
TARGET = 'exam_score'
SCORE_MAX = float(os.getenv('SPECTRA_SCORE_MAX', '10'))
GPA_MAX = float(os.getenv('SPECTRA_GPA_MAX', '10'))
LIMITS = [100, GPA_MAX, 24]

def load_data():
    path = DATA if DATA.exists() else ROOT / 'sample_data.csv'
    df = pd.read_csv(path)
    cols = FEATURES + [TARGET]
    df = df[cols].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    for col, maximum in zip(cols, LIMITS + [SCORE_MAX]):
        df = df[df[col].between(0, maximum)]
    if df.empty:
        raise ValueError('No valid records. Check column names and score scales.')
    return df, path.name

def band(score):
    return 'High' if score < .5*SCORE_MAX else 'Medium' if score < .7*SCORE_MAX else 'Low'

def summary():
    df, source = load_data()
    counts = df[TARGET].map(band).value_counts()
    hist, edges = np.histogram(df[TARGET], bins=np.linspace(0,SCORE_MAX,11))
    return dict(source=source, total=len(df), avg_score=round(df[TARGET].mean(),2), avg_gpa=round(df.previous_gpa.mean(),2), avg_attendance=round(df.attendance_percentage.mean(),2), avg_study=round(df.study_hours_per_day.mean(),2), bands={k:int(counts.get(k,0)) for k in ['High','Medium','Low']}, labels=[f'{a:g}–{b:g}' for a,b in zip(edges[:-1],edges[1:])], values=hist.tolist(), points=[{'x':float(x),'y':float(y)} for x,y in zip(df.head(100).study_hours_per_day,df.head(100).exam_score)], score_max=SCORE_MAX, gpa_max=GPA_MAX)

def predict(payload):
    vals = [float(payload[k]) for k in FEATURES]
    if not all(np.isfinite(v) and 0 <= v <= m for v,m in zip(vals,LIMITS)):
        raise ValueError('Inputs outside valid ranges.')
    if not MODEL.exists():
        raise FileNotFoundError('Train the model first: python train_model.py')
    bundle = joblib.load(MODEL)
    if bundle['score_max'] != SCORE_MAX or bundle['gpa_max'] != GPA_MAX:
        raise ValueError('Configured scales differ from training scales. Retrain.')
    score = float(bundle['model'].predict(pd.DataFrame([vals],columns=FEATURES))[0])
    warnings = [k for k,v in zip(FEATURES,vals) if not bundle['ranges'][k][0] <= v <= bundle['ranges'][k][1]]
    return dict(predicted_score=round(score,2), risk_level=band(score), outside_training_range=warnings, training_source=bundle['source'], score_max=SCORE_MAX)
