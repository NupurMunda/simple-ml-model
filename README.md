# Simple ML Model

Iris flower classifier using scikit-learn (Random Forest).

```
pip install -r requirements.txt
python train.py                       # trains, prints accuracy, saves model.joblib
python predict.py 5.1 3.5 1.4 0.2     # -> setosa
```

## Tests

```
python check_requirements.py          # verifies requirements.txt packages are installed
pip install -r requirements-dev.txt
pytest
```

## How the model is built (5 steps)

**1. Define the problem and get data.** Predict an iris species from 4 measurements (sepal and petal length/width). `load_iris` returns `X` (the features) and `y` (the species: 0 setosa, 1 versicolor, 2 virginica). It's a small built-in dataset, so there is nothing to download or clean.

**2. Split into train and test.** `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` holds back 20% of the data so the model is graded on flowers it hasn't seen. Without this you can't tell learning from memorising. `random_state` makes the split repeatable, and `stratify=y` keeps species balanced in both sets.

**3. Choose a model and train it.** `RandomForestClassifier(n_estimators=100)` is 100 decision trees that vote. It's accurate with little tuning, which makes it a good first model. `model.fit(X_train, y_train)` is where the learning happens.

**4. Evaluate, save and use.** `predict` on the test set, then `accuracy_score` and `classification_report` show how well it did (about 90% here). `joblib.dump` saves the trained model to `model.joblib`, and `predict.py` loads it to classify new measurements without retraining.

**5. Make it reliable and publish.**
- `train()` in `train.py` wraps steps 1-3 so tests can call it.
- `check_requirements.py` fails early with a clear message if a package in `requirements.txt` is missing.
- `tests/test_model.py` checks accuracy, valid outputs, known samples, reproducibility, the save/load round trip, bad input and the requirements check.
- `.github/workflows/tests.yml` runs the checks and tests on every push and pull request, on Python 3.10 and 3.12.
- `.gitignore` keeps generated files like `model.joblib` out of the repo. Rebuild them with `python train.py`.

The general pattern is: **data, split, train, evaluate, save, test, automate.**
