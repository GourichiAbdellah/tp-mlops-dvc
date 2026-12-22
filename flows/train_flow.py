import os
import re
import subprocess
import sys
from pathlib import Path

import mlflow
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE


ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI") or "http://127.0.0.1:5000"
DATA_POINTER = "data/raw/breast_cancer.csv.dvc"
MODEL_NAME = "breast-cancer-logreg"
PRODUCTION_ALIAS = "production"


def run_dvc(*arguments: str) -> str:
    logger = get_run_logger()
    command = [sys.executable, "-m", "dvc", *arguments]
    logger.info("DVC %s", " ".join(arguments))
    result = subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, "MLFLOW_TRACKING_URI": TRACKING_URI, "PYTHONIOENCODING": "utf-8"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.stdout.strip():
        logger.info("%s", result.stdout.strip())
    if result.stderr.strip():
        logger.warning("%s", result.stderr.strip())
    result.check_returncode()
    return result.stdout


@task(name="Synchroniser les données DVC", retries=2, retry_delay_seconds=5, cache_policy=NO_CACHE)
def sync_data() -> None:
    run_dvc("pull", DATA_POINTER)


@task(name="Entraîner et tracer dans MLflow", cache_policy=NO_CACHE)
def train_and_track() -> str:
    output = run_dvc("repro", "--force", "--no-run-cache", "train")
    run_ids = re.findall(r"^Run MLflow\s*:\s*([0-9a-f]{32})\s*$", output, re.MULTILINE)
    if len(run_ids) != 1:
        raise RuntimeError("L'entraînement doit retourner un seul identifiant de run MLflow.")
    return run_ids[0]


@task(name="Contrôler la qualité")
def check_quality(run_id: str, min_accuracy: float, min_f1_macro: float) -> str:
    client = mlflow.MlflowClient(tracking_uri=TRACKING_URI)
    run = client.get_run(run_id)
    if run.info.status != "FINISHED":
        raise RuntimeError(f"Le run {run_id} est au statut {run.info.status}.")

    accuracy = run.data.metrics.get("accuracy")
    f1_macro = run.data.metrics.get("f1_macro")
    if accuracy is None or f1_macro is None:
        raise ValueError("Le contrôle qualité requiert accuracy et f1_macro.")

    get_run_logger().info(
        "Accuracy %.5f (seuil %.2f), F1 macro %.5f (seuil %.2f)",
        accuracy, min_accuracy, f1_macro, min_f1_macro,
    )
    if not (min_accuracy <= accuracy <= 1.0 and min_f1_macro <= f1_macro <= 1.0):
        raise ValueError("Le modèle ne satisfait pas les seuils de qualité.")

    models = run.outputs.model_outputs if run.outputs else []
    if len(models) != 1:
        raise RuntimeError("Le run validé doit contenir exactement un modèle.")
    return models[0].model_id


@task(name="Promouvoir le modèle dans le registre", cache_policy=NO_CACHE)
def promote_model(model_id: str) -> str:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    version = mlflow.register_model(f"models:/{model_id}", MODEL_NAME)
    if version.status != "READY":
        raise RuntimeError(f"La version {version.version} est au statut {version.status}.")

    client = mlflow.MlflowClient(tracking_uri=TRACKING_URI, registry_uri=TRACKING_URI)
    client.set_registered_model_alias(MODEL_NAME, PRODUCTION_ALIAS, version.version)
    get_run_logger().info(
        "Modèle %s, version %s, alias @%s",
        MODEL_NAME, version.version, PRODUCTION_ALIAS,
    )
    return version.version


@flow(name="entrainement-dvc-mlflow", log_prints=True)
def train_flow(min_accuracy: float = 0.95, min_f1_macro: float = 0.95) -> str:
    synced_data = sync_data.submit()
    training_run = train_and_track.submit(wait_for=[synced_data])
    validated_model = check_quality.submit(training_run, min_accuracy, min_f1_macro)
    return promote_model.submit(validated_model).result()


if __name__ == "__main__":
    train_flow()
