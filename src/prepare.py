from pathlib import Path

from sklearn.datasets import load_breast_cancer


ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = load_breast_cancer(as_frame=True)
    output = ROOT / "data" / "raw" / "breast_cancer.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset.frame.to_csv(output, index=False, lineterminator="\n")
    print(f"Extraction de {len(dataset.frame)} lignes et {len(dataset.feature_names)} variables.")
    print(f"Fichier cree dans {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
