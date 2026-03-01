from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("insurance_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    age = float(request.form["age"])
    sex = float(request.form["sex"])
    bmi = float(request.form["bmi"])
    children = float(request.form["children"])
    smoker = float(request.form["smoker"])
    region_northwest = float(request.form["region_northwest"])
    region_southeast = float(request.form["region_southeast"])
    region_southwest = float(request.form["region_southwest"])

    features = np.array([[age, sex, bmi, children, smoker,
                          region_northwest, region_southeast, region_southwest]])

    prediction = model.predict(features)

    return render_template("index.html",
                           prediction_text=f"Predicted Insurance Cost: ₹ {prediction[0]:,.2f}")
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)