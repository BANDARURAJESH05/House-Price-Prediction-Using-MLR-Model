import flask
from flask import Flask
from flask import request, render_template
import numpy as np
import pickle
import sklearn
from sklearn.linear_model import LinearRegression


# Load the trained multiple linear regression model
with open("MLR.pkl", "rb") as t:
    reg = pickle.load(t)

app = Flask(__name__)

@app.route('/')
def main_page():
    return render_template("index.html")

@app.route("/predict", methods=['GET', 'POST'])
def fun3():
    # Collect all form values in the order the HTML form sends them
    # e.g. ['3','2','1800','5000','1','0','0','3','1800','0','1990','0','5','0','2','5','2014']
    a = [float(i) for i in request.form.values()]

    # Reshape into 2D array since predict() expects shape (n_samples, n_features)
    f = np.array([a])  # -> [[3.0, 2.0, 1800.0, ...]]  shape (1, 17)

    # Predict returns a 1D array for LinearRegression -> [price]
    sol = reg.predict(f)[0]  # single predicted price value

    return render_template("index.html", prediction_text=f"Predicted Price: {sol:,.2f}")


if __name__ == "__main__":
    app.run(debug=True)  # link : http://127.0.0.1:5000/