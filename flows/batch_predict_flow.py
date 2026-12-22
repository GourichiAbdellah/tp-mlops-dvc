import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.sklearn
import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE


ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI") or "http://127.0.0.1:5000"
MODEL_NAME = "breast-cancer-logreg"
PRODUCTION_ALIAS = "production"


@task(name="Lire le lot d'observations", cache_policy=NO_CACHE)
def read_batch(input_path: str) -> pd.DataFrame:
    path = ROOT / input_path
    batch = pd.read_csv(path)
    if batch.empty:
        raise ValueError(f"Le fichier {path} ne contient aucune observation.")
    get_run_logger().info("%s observations lues dans %s", len(batch), path)
    return batch


@task(name="Prédire avec le modèle de production", cache_policy=NO_CACHE)
def predict_batch(batch: pd.DataFrame) -> pd.DataFrame:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    client = mlflow.MlflowClient(tracking_uri=TRACKING_URI, registry_uri=TRACKING_URI)
    version = client.get_model_version_by_alias(MODEL_NAME, PRODUCTION_ALIAS)

    # Résoudre l'alias une seule fois par lot pour tracer la version réellement chargée.
    model_uri = f"models:/{MODEL_NAME}/{version.version}"
    model = mlflow.sklearn.load_model(model_uri)
    feature_columns = list(model.feature_names_in_)
    missing_columns = [name for name in feature_columns if name not in batch.columns]
    if missing_columns:
        raise ValueError(f"Variables manquantes dans le lot: {', '.join(missing_columns)}")

    predictions = model.predict(batch.loc[:, feature_columns])
    get_run_logger().info(
        "Modèle %s, alias @%s, version utilisée %s",
        MODEL_NAME, PRODUCTION_ALIAS, version.version,
    )
    return pd.DataFrame({
        "ligne": range(1, len(batch) + 1),
        "prediction": predictions,
        "model_version": version.version,
    })


@task(name="Écrire le fichier de prédictions", cache_policy=NO_CACHE)
def write_predictions(predictions: pd.DataFrame, output_path: str) -> str:
    path = ROOT / output_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        temporary_csv = Path(temporary) / path.name
        predictions.to_csv(temporary_csv, index=False)
        temporary_csv.replace(path)
    get_run_logger().info("%s prédictions enregistrées dans %s", len(predictions), path)
    return str(path)


@flow(name="prediction-par-lot", log_prints=True)
def batch_predict_flow(
    input_path: str = "data/inference/batch_today.csv",
    output_path: str = "outputs/predictions_today.csv",
) -> str:
    batch = read_batch.submit(input_path)
    predictions = predict_batch.submit(batch)
    return write_predictions.submit(predictions, output_path).result()


if __name__ == "__main__":
    batch_predict_flow.serve(
        name="deployment-batch-quotidien",
        interval=60,
        pause_on_shutdown=True,
    )
