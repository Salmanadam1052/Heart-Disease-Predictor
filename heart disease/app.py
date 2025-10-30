
from flask import Flask, render_template, request, flash
import joblib, pandas as pd, numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

app = Flask(__name__)
app.secret_key = 'heartcheck2025'

MODEL = joblib.load('heart_failure_model.pkl')

# ---------- PRE-PROCESSING (exact copy of training) ----------
le_sex   = LabelEncoder().fit(['M','F'])
le_cp    = LabelEncoder().fit(['TA','ATA','NAP','ASY'])
le_angina= LabelEncoder().fit(['N','Y'])
le_slope = LabelEncoder().fit(['Up','Flat','Down'])

scaler_oldpeak = MinMaxScaler().fit([[0],[6.2]])
scaler_age     = StandardScaler().fit(np.array([28,77]).reshape(-1,1))
scaler_chol    = StandardScaler().fit(np.array([85,603]).reshape(-1,1))
scaler_hr      = StandardScaler().fit(np.array([60,202]).reshape(-1,1))
# ----------------------------------------------------------------

@app.route("/", methods=["GET","POST"])
def predict():
    if request.method == "POST":
        try:
            raw = {
                'Age'          : float(request.form['age']),
                'Sex'          : request.form['sex'],
                'ChestPainType': request.form['chest_pain'],
                'Cholesterol'  : float(request.form['cholesterol']),
                'FastingBS'    : int(request.form['fasting_bs']),
                'MaxHR'        : float(request.form['max_hr']),
                'ExerciseAngina':request.form['exercise_angina'],
                'Oldpeak'      : float(request.form['oldpeak']),
                'ST_Slope'     : request.form['st_slope']
            }

            processed = {
                'Age'          : scaler_age.transform([[raw['Age']]])[0][0],
                'Sex'          : le_sex.transform([raw['Sex']])[0],
                'ChestPainType': le_cp.transform([raw['ChestPainType']])[0],
                'Cholesterol'  : scaler_chol.transform([[raw['Cholesterol']]])[0][0],
                'FastingBS'    : raw['FastingBS'],
                'MaxHR'        : scaler_hr.transform([[raw['MaxHR']]])[0][0],
                'ExerciseAngina':le_angina.transform([raw['ExerciseAngina']])[0],
                'Oldpeak'      : scaler_oldpeak.transform([[raw['Oldpeak']]])[0][0],
                'ST_Slope'     : le_slope.transform([raw['ST_Slope']])[0]
            }

            df   = pd.DataFrame([processed])
            pred = MODEL.predict(df)[0]
            prob = MODEL.predict_proba(df)[0]

            prob_no  = prob[0]
            prob_yes = prob[1]

            return render_template(
                "index.html",
                result   = "Heart Disease" if pred==1 else "No Heart Disease",
                prob_no  = f"{prob_no:.1%}",
                prob_yes = f"{prob_yes:.1%}",
                risk     = "High Risk – Consult a Doctor" if pred==1 else "Low Risk",
                show_result=True,
                prob_yes_val = prob_yes*100,   # for CSS
                prob_no_val  = prob_no*100     # for CSS
            )
        except Exception as e:
            flash(f"Input error: {e}", "danger")

    return render_template("index.html", show_result=False)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)