"""Predict an Iris species: python predict.py 5.1 3.5 1.4 0.2"""
import sys
import joblib
from sklearn.datasets import load_iris

if len(sys.argv) != 5:
    sys.exit("Usage: python predict.py sepal_len sepal_wid petal_len petal_wid")
model = joblib.load("model.joblib")
features = [[float(a) for a in sys.argv[1:]]]
print(load_iris().target_names[model.predict(features)[0]])
