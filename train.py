"""Compare classifiers on grouped validation folds and evaluate the winner once."""

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from common import MODEL, ROOT, TARGET, build_pipeline, read_data

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
REPORTS = ROOT / "reports"


def metrics(model, x, y):
    scores = model.predict_proba(x)[:, 1]
    predictions = (scores >= 0.5).astype(int)
    return {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(y, predictions, zero_division=0),
        "Recall": recall_score(y, predictions),
        "F1": f1_score(y, predictions),
        "ROC-AUC": roc_auc_score(y, scores),
    }


def compare(x, y, groups):
    candidates = {
        "Majority baseline": build_pipeline(DummyClassifier(strategy="prior"), False),
        "Logistic regression": build_pipeline(LogisticRegression(), False),
        "Logistic + features": build_pipeline(LogisticRegression()),
        "Decision tree": build_pipeline(DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=20, random_state=SEED), False),
        "Random forest": build_pipeline(RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, random_state=SEED), False),
        "Forest + features": build_pipeline(RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, random_state=SEED)),
    }
    folds = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    rows = []
    for name, model in candidates.items():
        for train, valid in folds.split(x, y, groups):
            model.fit(x.iloc[train], y.iloc[train])
            rows.append({"Model": name, **metrics(model, x.iloc[valid], y.iloc[valid])})
    table = pd.DataFrame(rows).groupby("Model").mean().sort_values("ROC-AUC", ascending=False)
    table.to_csv(REPORTS / "comparison.csv")
    print(table.round(4))
    winner = table.index[0]
    print("Selected:", winner)
    return candidates[winner].fit(x, y)


def explore(data):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    income = pd.cut(data.AnnualIncome, [0, 600000, 1000000, 1400000, np.inf],
                    labels=["<=600k", "600k-1m", "1m-1.4m", ">1.4m"])
    for ax, group, label in zip(axes, [income, data.FrequentFlyer, data.EverTravelledAbroad],
                                ["Annual income (INR)", "Frequent flyer", "Travelled abroad"]):
        summary = data.groupby(group, observed=True)[TARGET].agg(["mean", "size"])
        print(label, summary.round(4), sep="\n")
        bars = ax.bar(summary.index.astype(str), summary["mean"] * 100, color="#087e83")
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set(ylim=(0, 105), title=label)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Customers who purchased (%)")
    fig.suptitle("Purchase rates in the training data", fontsize=16)
    fig.savefig(REPORTS / "purchase_rates.png", dpi=150)
    plt.close(fig)


def main():
    REPORTS.mkdir(exist_ok=True)
    data = read_data(ROOT / "data/TravelInsurancePrediction.csv", training=True)
    x, y = data.drop(columns=TARGET), data[TARGET]
    print("Missing values:", data.isna().sum().sum(), "Repeated profiles:", x.duplicated().sum())
    # Matching profiles can have opposite outcomes. Keep them on the same side.
    groups = x.groupby(list(x.columns), dropna=False).ngroup()
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(split.split(x, y, groups))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    print("Training:", len(train), "Holdout:", len(test))
    explore(data.iloc[train])
    model = compare(x.iloc[train], y.iloc[train], groups.iloc[train])
    holdout, actual = x.iloc[test], y.iloc[test]
    results = metrics(model, holdout, actual)
    print("Holdout:", results)
    print(confusion_matrix(actual, model.predict_proba(holdout)[:, 1] >= 0.5))
    pd.DataFrame([results]).to_csv(REPORTS / "holdout.csv", index=False)

    # Shuffle original columns so derived features are recalculated each time.
    changes = permutation_importance(model, holdout, actual, scoring="roc_auc",
                                     n_repeats=10, random_state=SEED)
    importance = pd.Series(changes.importances_mean, index=x.columns).sort_values()
    print(importance)
    ax = importance.plot.barh(color="#285785", figsize=(8, 4))
    ax.set_xlabel("Mean decrease in holdout ROC-AUC after shuffling")
    ax.set_title("Which inputs did the model rely on?")
    plt.tight_layout()
    plt.savefig(REPORTS / "importance.png", dpi=150)
    plt.close()
    joblib.dump(model, MODEL)


if __name__ == "__main__":
    main()
