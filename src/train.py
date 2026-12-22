import hashlib
import json
import os
import subprocess
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, accuracy_score, f1_score
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]


def git_output(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    params_path = ROOT / "params.yaml"
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    model_params = params["model"]
    split_params = params["split"]

    csv_path = ROOT / "data" / "raw" / "breast_cancer.csv"
    pointer_path = csv_path.with_suffix(".csv.dvc")
    pointer = yaml.safe_load(pointer_path.read_text(encoding="utf-8"))
    data_md5 = hashlib.md5(csv_path.read_bytes(), usedforsecurity=False).hexdigest()
    if data_md5 != pointer["outs"][0]["md5"]:
        raise ValueError("Le CSV local ne correspond pas au pointeur DVC.")

    git_commit = git_output("rev-parse", "HEAD")
    changed_inputs = git_output(
        "status", "--porcelain", "--", "src/prepare.py", "src/preprocess.py",
        "src/train.py", "dvc.yaml", "params.yaml", "data/raw/breast_cancer.csv.dvc",
    )
    prepared = joblib.load(ROOT / "data" / "prepared" / "dataset.joblib")
    data_rows = len(prepared["y_train"]) + len(prepared["y_test"])

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI") or "http://127.0.0.1:5000"
    )
    mlflow.set_experiment("Breast Cancer DVC")
    run_name = f"LogReg C={model_params['C']} ({data_rows} lignes)"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({
            "git_commit": git_commit,
            "git_dirty": str(bool(changed_inputs)).lower(),
            "data_md5": data_md5,
        })
        mlflow.log_params({
            "C": model_params["C"],
            "max_iter": model_params["max_iter"],
            "test_size": split_params["test_size"],
            "random_state": split_params["random_state"],
            "data_rows": data_rows,
        })
        mlflow.log_artifact(str(params_path), artifact_path="provenance")
        mlflow.log_artifact(str(pointer_path), artifact_path="provenance")

        classifier = LogisticRegression(
            C=model_params["C"],
            max_iter=model_params["max_iter"],
        )
        classifier.fit(prepared["X_train"], prepared["y_train"])
        predictions = classifier.predict(prepared["X_test"])
        metrics = {
            "accuracy": float(accuracy_score(prepared["y_test"], predictions)),
            "f1_macro": float(
                f1_score(prepared["y_test"], predictions, average="macro", zero_division=0)
            ),
        }

        model = Pipeline([
            ("scaler", prepared["scaler"]),
            ("classifier", classifier),
        ])
        input_example = pd.read_csv(csv_path, nrows=3).drop(columns="target")
        mlflow.sklearn.log_model(
            sk_model=model,
            name="logistic_regression",
            serialization_format="skops",
            input_example=input_example,
        )
        mlflow.log_metrics(metrics)

        figure = Figure(figsize=(5, 4), layout="tight")
        axes = figure.subplots()
        RocCurveDisplay.from_predictions(
            prepared["y_test"],
            classifier.predict_proba(prepared["X_test"])[:, 1],
            pos_label=1,
            ax=axes,
        )
        axes.set_title("Courbe ROC")
        mlflow.log_figure(figure, "reports/roc_curve.png")

        model_path = ROOT / "models" / "model.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path, compress=3)

        metrics_path = ROOT / "reports" / "metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        mlflow.log_artifact(str(metrics_path), artifact_path="reports")
        print(f"Run MLflow : {run.info.run_id}")
        print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
