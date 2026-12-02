"""Export SPECTRA summary analytics and trained GradientBoosting trees for the static GitHub Pages demo."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from core import FEATURES, GPA_MAX, LIMITS, MODEL, ROOT, SCORE_MAX, summary


def export_tree(tree):
    return {
        'l': tree.children_left.tolist(),
        'r': tree.children_right.tolist(),
        'f': tree.feature.tolist(),
        't': [float(x) for x in tree.threshold],
        'v': [float(x[0][0]) for x in tree.value],
    }


def eval_exported(exported_model, vals):
    score = exported_model['init']
    lr = exported_model['learning_rate']
    for tree in exported_model['trees']:
        node = 0
        while tree['l'][node] != -1:
            if vals[tree['f'][node]] <= tree['t'][node]:
                node = tree['l'][node]
            else:
                node = tree['r'][node]
        score += lr * tree['v'][node]
    return score


def main():
    if not MODEL.exists():
        raise FileNotFoundError('Train the model first: python train_model.py')

    bundle = joblib.load(MODEL)
    gbr = bundle['model']
    exported_model = {
        'source': bundle['source'],
        'score_max': float(bundle['score_max']),
        'gpa_max': float(bundle['gpa_max']),
        'features': FEATURES,
        'limits': [float(x) for x in LIMITS],
        'ranges': bundle['ranges'],
        'init': float(gbr.init_.predict(np.zeros((1, len(FEATURES))))[0]),
        'learning_rate': float(gbr.learning_rate),
        'trees': [export_tree(est.tree_) for est in gbr.estimators_[:, 0]],
    }

    sample_inputs = [
        [85.0, 7.5, 3.0],
        [45.0, 3.2, 0.5],
        [98.0, 9.5, 6.0],
    ]
    for vals in sample_inputs:
        expected = float(gbr.predict(pd.DataFrame([vals], columns=FEATURES))[0])
        actual = eval_exported(exported_model, vals)
        assert abs(expected - actual) < 1e-9, f'Mismatch for {vals}: {expected} vs {actual}'

    payload = {
        'summary': summary(),
        'model': exported_model,
    }
    out_path = ROOT / 'docs' / 'data' / 'demo-data.js'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        'window.SPECTRA_DEMO = ' + json.dumps(payload, separators=(',', ':')) + ';\n',
        encoding='utf-8',
    )
    print(f'Exported static demo data to {out_path} ({out_path.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
