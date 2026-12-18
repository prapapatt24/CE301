"""
Evaluation harness shared by every method (CSP+LDA, FBCSP, Riemannian, EEGNet).

A method is plugged in as a *factory*: a function returning a fresh, unfitted
sklearn-style estimator that takes X of shape (trials, channels, samples).
A new model is built for every fold, so nothing fitted on test data can leak in.

Outputs (in results/):
  <method>_folds.csv     one row per subject x CV scheme x fold
  <method>_summary.csv   per-subject mean/std of accuracy and kappa
"""
import os
from pathlib import Path

os.environ.setdefault("MNE_LOGGING_LEVEL", "ERROR")   # also silences parallel workers

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

PREP_DIR = Path("prepared")
OUT_DIR = Path("results")
SUBJECTS = list("abcdefg")
ARTIFICIAL = {"c", "d", "e"}        # revealed in competition results
SEED = 42
N_FOLDS = 10
SCHEMES = ("shuffled_10fold", "chronological")


def load_subject(s, prep_dir=PREP_DIR):
    """Load one prepared subject -> X, y, class names, channel names, 2D positions."""
    z = np.load(Path(prep_dir) / f"subject_{s}.npz")
    return (z["X"], z["y"], [str(c) for c in z["classes"]],
            [str(c) for c in z["ch_names"]], z["xy"])


def cv_splits(y, scheme):
    """Return a list of (train_idx, test_idx) pairs."""
    n = len(y)
    if scheme == "shuffled_10fold":
        return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
                    .split(np.zeros(n), y))
    if scheme == "chronological":          # first half -> second half (~run 1 -> run 2)
        half = n // 2
        return [(np.arange(half), np.arange(half, n))]
    raise ValueError(f"unknown scheme: {scheme}")


def evaluate(make_model, X, y, scheme):
    """Fit a fresh model on each training fold and score it on the test fold."""
    rows = []
    for fold, (tr, te) in enumerate(cv_splits(y, scheme)):
        model = make_model()                      # fresh model every fold
        model.fit(X[tr], y[tr])                   # fitted on training trials only
        pred = model.predict(X[te])
        rows.append({"scheme": scheme, "fold": fold,
                     "accuracy": accuracy_score(y[te], pred),
                     "kappa": cohen_kappa_score(y[te], pred)})
    return rows


def run_all(make_model, method, schemes=SCHEMES, prep_dir=PREP_DIR):
    """Evaluate one method on every prepared subject -> DataFrame of fold results."""
    rows = []
    for s in SUBJECTS:
        if not (Path(prep_dir) / f"subject_{s}.npz").exists():
            print(f"skip {s}: not prepared")
            continue
        X, y, classes, _, _ = load_subject(s, prep_dir)
        meta = {"subject": s, "artificial": s in ARTIFICIAL,
                "classes": f"{classes[0]} vs {classes[1]}", "method": method}
        for scheme in schemes:
            rows += [{**meta, **r} for r in evaluate(make_model, X, y, scheme)]
    return pd.DataFrame(rows)


def save_results(folds, method, out_dir=OUT_DIR):
    """Write fold + summary CSVs and print per-subject and group accuracy."""
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    tag = method.lower().replace("+", "_")
    folds.to_csv(out_dir / f"{tag}_folds.csv", index=False)

    summary = (folds.groupby(["subject", "artificial", "classes", "scheme"])
               [["accuracy", "kappa"]].agg(["mean", "std"]).round(3))
    summary.to_csv(out_dir / f"{tag}_summary.csv")

    per_subj = folds.groupby(["subject", "artificial", "scheme"])["accuracy"].mean()
    print(f"\n{method}: mean accuracy per subject\n",
          per_subj.unstack("scheme").round(3), sep="")
    print("\nGroup mean accuracy")
    for label, flag in (("real (a,b,f,g)", False), ("artificial (c,d,e)", True)):
        sub = per_subj[per_subj.index.get_level_values("artificial") == flag]
        print(f"  {label:20s}", sub.groupby("scheme").mean().round(3).to_dict())
    return summary