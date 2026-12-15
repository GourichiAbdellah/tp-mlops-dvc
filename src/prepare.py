from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_csv(ROOT / "data" / "raw" / "breast_cancer.csv")
    extracted = {
        "features": data.drop(columns="target"),
        "labels": data["target"],
    }
    output = ROOT / "data" / "extracted" / "dataset.joblib"
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(extracted, output, compress=3)
    print(f"Extraction de {len(data)} lignes et {len(extracted['features'].columns)} variables.")
    print(f"Fichier cree dans {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
