import os, pickle
import pandas as pd
from flask import Flask, request, render_template
from sklearn.impute import SimpleImputer
SimpleImputer._fill_dtype = property(lambda self: self._fit_dtype)

app = Flask(__name__)
DOSSIER = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(DOSSIER, "solar_model.pkl"), "rb") as f:
    model = pickle.load(f)

scaler = None
chemin = os.path.join(DOSSIER, "scaler.pkl")
if os.path.exists(chemin):
    with open(chemin, "rb") as f:
        scaler = pickle.load(f)

features = list((scaler if scaler is not None else model).feature_names_in_)

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        X = pd.DataFrame([[float(request.form[c]) for c in features]], columns=features)
        if scaler is not None:
            X = scaler.transform(X)
        result = round(float(model.predict(X).ravel()[0]), 2)
    return render_template("index.html", features=features, result=result)

if __name__ == "__main__":
    app.run(debug=True)
    