import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from core import load_data, FEATURES, TARGET, MODEL, SCORE_MAX, GPA_MAX

def train():
    df, source = load_data()
    X_train,X_test,y_train,y_test = train_test_split(df[FEATURES],df[TARGET],test_size=.2,random_state=42)
    model = GradientBoostingRegressor(n_estimators=200,max_depth=3,learning_rate=.05,random_state=42)
    model.fit(X_train,y_train)
    pred = model.predict(X_test)
    baseline = LinearRegression().fit(X_train[['previous_gpa']],y_train)
    print('Training source:',source)
    print('MAE:',mean_absolute_error(y_test,pred))
    print('R2:',r2_score(y_test,pred))
    print('GPA-only baseline MAE:',mean_absolute_error(y_test,baseline.predict(X_test[['previous_gpa']])))
    for k,v in zip(FEATURES,model.feature_importances_): print(k,v)
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(model=model,source=source,score_max=SCORE_MAX,gpa_max=GPA_MAX,ranges={k:[float(X_train[k].min()),float(X_train[k].max())] for k in FEATURES}),MODEL)
    print('Saved:',MODEL)

if __name__ == '__main__': train()
