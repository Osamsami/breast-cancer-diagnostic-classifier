"""Nested KNN evaluation on WDBC. Keep the original demo artifacts intact."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent


def load_data():
    df = pd.read_csv(ROOT / "data.csv").drop(columns=["id", "Unnamed: 32"], errors="ignore")
    y = df.pop("diagnosis").map({"M": 1, "B": 0})
    if y.isna().any() or not np.isfinite(df.to_numpy()).all():
        raise ValueError("Check feature values and diagnosis labels")
    return df, y


def select(x, y):
    pipeline = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier())])
    search = GridSearchCV(
        pipeline, {"knn__n_neighbors": range(1, 21)},
        cv=StratifiedKFold(5, shuffle=True, random_state=71),
        scoring="accuracy", error_score="raise"
    )
    return search.fit(x, y).best_estimator_


def evaluate(x, y):
    outer = StratifiedKFold(5, shuffle=True, random_state=70)
    predictions = np.full(len(y), -1)
    for train, test in outer.split(x, y):
        assert not np.intersect1d(train, test).size
        assert np.all(predictions[test] == -1)
        model = select(x.iloc[train], y.iloc[train])
        assert model["scale"].n_samples_seen_ == len(train)
        predictions[test] = model.predict(x.iloc[test])
        print(len(test), model["knn"].n_neighbors, np.mean(predictions[test] == y.iloc[test]))
    assert (predictions >= 0).all()
    print(confusion_matrix(y, predictions))
    print(classification_report(y, predictions, digits=5))
    return predictions


def main():
    x, y = load_data()
    evaluate(x, y)
    demo = select(x, y)
    folder = ROOT / "models" / "nested"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(demo["scale"], folder / "scaler.joblib")
    joblib.dump(demo["knn"], folder / "knn_model.joblib")
    joblib.dump(list(x.columns), folder / "feature_names.joblib")
    print("Full-data demo k", demo["knn"].n_neighbors)


if __name__ == "__main__":
    main()
