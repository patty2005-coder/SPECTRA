from flask import Flask, render_template, request, jsonify
from core import summary, predict, SCORE_MAX, GPA_MAX

app = Flask(__name__)

@app.get('/')
def home():
    return render_template('home.html')

@app.get('/dashboard')
def dashboard():
    try: return render_template('dashboard.html', s=summary())
    except (ValueError, KeyError, OSError) as exc: return render_template('error.html', message=str(exc)),400

@app.route('/predict-page', methods=['GET','POST'])
def predict_page():
    result = error = None
    if request.method == 'POST':
        try: result = predict(request.form)
        except (ValueError, KeyError, TypeError, OSError) as exc: error = str(exc)
    return render_template('predict.html', result=result,error=error,gpa_max=GPA_MAX, form=request.form)

@app.get('/api/health')
def health(): return jsonify(status='ok')

@app.get('/api/summary')
def api_summary():
    try: return jsonify(summary())
    except (ValueError, KeyError, OSError) as exc: return jsonify(error=str(exc)),400

@app.post('/api/predict')
def api_predict():
    try: return jsonify(predict(request.get_json(silent=True) or {}))
    except FileNotFoundError as exc: return jsonify(error=str(exc)),503
    except (ValueError, KeyError, TypeError, OSError) as exc: return jsonify(error=str(exc)),400

if __name__ == '__main__': app.run(port=5000)
