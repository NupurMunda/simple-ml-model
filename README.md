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
