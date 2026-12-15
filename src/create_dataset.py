import argparse
from pathlib import Path

from sklearn.datasets import load_breast_cancer


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Creer une version reproductible du dataset Breast Cancer.")
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    original = load_breast_cancer(as_frame=True).frame
    if not 1 <= args.rows <= len(original):
        parser.error(f"--rows doit etre compris entre 1 et {len(original)}.")
    data = original.sample(n=args.rows, random_state=args.seed).sort_index()

    output = ROOT / "data" / "raw" / "breast_cancer.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".csv.tmp")
    data.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(output)
    print(f"Dataset cree : {len(data)} lignes dans {output.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
