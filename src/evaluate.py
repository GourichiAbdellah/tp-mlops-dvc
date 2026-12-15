import json
from pathlib import Path

import joblib
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT / "params.yaml").open(encoding="utf-8") as stream:
        params = yaml.safe_load(stream)

    prepared = joblib.load(ROOT / "data" / "prepared" / "dataset.joblib")
    classifier = LogisticRegression(
        C=params["model"]["C"],
        max_iter=params["model"]["max_iter"],
    )
    classifier.fit(prepared["X_train"], prepared["y_train"])
    predictions = classifier.predict(prepared["X_test"])
    metrics = {
        "accuracy": float(accuracy_score(prepared["y_test"], predictions)),
        "f1_macro": float(f1_score(prepared["y_test"], predictions, average="macro", zero_division=0)),
    }

    model = Pipeline([
        ("scaler", prepared["scaler"]),
        ("classifier", classifier),
    ])
    model_path = ROOT / "models" / "model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)

    metrics_path = ROOT / "reports" / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
