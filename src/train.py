from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT / "params.yaml").open(encoding="utf-8") as stream:
        params = yaml.safe_load(stream)

    data = pd.read_csv(ROOT / "data" / "raw" / "breast_cancer.csv")
    features = data.drop(columns="target")
    labels = data["target"]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=params["split"]["test_size"],
        random_state=params["split"]["random_state"],
        stratify=labels,
    )

    scaler = StandardScaler()
    prepared = {
        "X_train": scaler.fit_transform(x_train),
        "X_test": scaler.transform(x_test),
        "y_train": y_train.to_numpy(),
        "y_test": y_test.to_numpy(),
        "scaler": scaler,
    }

    output = ROOT / "data" / "prepared" / "dataset.joblib"
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(prepared, output, compress=3)
    print(f"Preparation de {len(x_train)} lignes d'entrainement et {len(x_test)} lignes de test.")
    print("StandardScaler ajuste sur le jeu d'entrainement.")


if __name__ == "__main__":
    main()
