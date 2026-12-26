"""Score a customer CSV with the locally trained model."""

import argparse
from pathlib import Path

import joblib

from common import MODEL, ROOT, read_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=ROOT / "data/customers.csv")
    args = parser.parse_args()
    if not MODEL.exists():
        parser.error("Run python train.py first.")
    try:
        customers = read_data(args.csv)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    # Only load the artifact produced locally by train.py.
    model = joblib.load(MODEL)
    scores = model.predict_proba(customers)[:, 1]
    customers["PurchaseScore"] = scores.round(4)
    customers["LikelyToBuy"] = scores >= 0.5
    print(customers.to_csv(index=False, lineterminator="\n"), end="")


if __name__ == "__main__":
    main()
