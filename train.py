"""Train a simple Iris flower classifier and save it."""
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def train(random_state=42, test_size=0.2):
    """Train the model; return (model, X_test, y_test)."""
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model = RandomForestClassifier(n_estimators=100, random_state=random_state)
    model.fit(X_train, y_train)
    return model, X_test, y_test


if __name__ == "__main__":
    model, X_test, y_test = train()
    pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, pred):.3f}")
    print(classification_report(y_test, pred, target_names=load_iris().target_names))
    joblib.dump(model, "model.joblib")
    print("Saved model.joblib")
