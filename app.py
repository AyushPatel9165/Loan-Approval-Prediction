from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open("loan_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.form

    # Get features
    education = data["education"]
    self_employed = data["self_employed"]
    no_of_dependents = float(data["no_of_dependents"])
    income_annum = float(data["income_annum"])
    loan_amount = float(data["loan_amount"])
    loan_term = float(data["loan_term"])
    cibil_score = float(data["cibil_score"])
    residential_assets_value = float(data["residential_assets_value"])
    commercial_assets_value = float(data["commercial_assets_value"])

    # Encode categorical manually
    education_encoded = 1 if education.lower() in ["graduate","postgraduate"] else 0
    self_employed_encoded = 1 if self_employed.lower() == "yes" else 0

    features = np.array([[education_encoded, self_employed_encoded,
                          no_of_dependents, income_annum, loan_amount, loan_term,
                          cibil_score, residential_assets_value, commercial_assets_value]])

    prediction = model.predict(features)[0]

    result = "Approved" if prediction == 1 else "Rejected"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)