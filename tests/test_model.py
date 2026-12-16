import sys
from pathlib import Path

import joblib
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_requirements
from train import train


@pytest.fixture(scope="module")
def trained():
    return train()


def test_accuracy_above_threshold(trained):
    model, X_test, y_test = trained
    assert model.score(X_test, y_test) >= 0.85


def test_predictions_are_valid_classes(trained):
    model, X_test, _ = trained
    assert set(model.predict(X_test)) <= {0, 1, 2}


def test_known_samples(trained):
    model, _, _ = trained
    assert model.predict([[5.1, 3.5, 1.4, 0.2]])[0] == 0  # setosa
    assert model.predict([[6.7, 3.0, 5.2, 2.3]])[0] == 2  # virginica


def test_training_is_deterministic():
    m1, X, _ = train(random_state=1)
    m2, _, _ = train(random_state=1)
    assert (m1.predict(X) == m2.predict(X)).all()


def test_save_and_load_roundtrip(trained, tmp_path):
    model, X_test, _ = trained
    path = tmp_path / "m.joblib"
    joblib.dump(model, path)
    assert (joblib.load(path).predict(X_test) == model.predict(X_test)).all()


def test_wrong_feature_count_raises(trained):
    model, _, _ = trained
    with pytest.raises(ValueError):
        model.predict([[1.0, 2.0]])


def test_requirements_installed():
    assert check_requirements.check(Path(__file__).resolve().parents[1] / "requirements.txt") == []


def test_requirements_check_detects_missing(tmp_path):
    f = tmp_path / "r.txt"
    f.write_text("scikit-learn>=1.0\nnot-a-real-package-xyz\n# comment\n")
    assert check_requirements.check(f) == ["not-a-real-package-xyz"]
