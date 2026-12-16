"""Overfitting as model complexity grows (course module "Model Evaluation & Overfitting").

Training-fold and validation-fold ROC-AUC from the same grouped 5-fold CV as the models
(StratifiedGroupKFold, groups = identical input profiles, seed 42), with Member 2's preprocessing
refit inside every training fold (T05.build_fold_preprocessor).
  Panel (a): decision tree depth, with min_samples_leaf = 1 (no other brake) and = 25 (T08's choice)
  Panel (b): logistic regression regularisation strength C (L2, no class weights, liblinear)
"""
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from _common import CAT, OUT, ROOT, SEED, load_raw

sys.path.insert(0, str(ROOT))
import T05_evaluation_framework as T05  # noqa: E402

Xtr, _, ytr, _ = load_raw()
Xtr[CAT] = Xtr[CAT].astype("object")
groups = pd.factorize(pd.util.hash_pandas_object(Xtr.astype(str), index=False))[0]
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def curve(estimator):
    pipe = Pipeline([("pre", T05.build_fold_preprocessor()), ("clf", clone(estimator))])
    r = cross_validate(pipe, Xtr, ytr, groups=groups, cv=cv, scoring="roc_auc", return_train_score=True, n_jobs=-1)
    return r["train_score"].mean(), r["test_score"].mean(), r["test_score"].std()


rows = []
depths = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 25, 30, None]
for leaf in (1, 25):
    for d in depths:
        tr, va, sd = curve(DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, random_state=SEED))
        rows.append({"Model": "Decision Tree", "Setting": f"min_samples_leaf={leaf}", "Complexity": "none" if d is None else d,
                     "Train_ROC_AUC": tr, "Validation_ROC_AUC": va, "Validation_SD": sd})
        print(rows[-1], flush=True)
for C in [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]:
    tr, va, sd = curve(LogisticRegression(solver="liblinear", C=C, max_iter=5000, random_state=SEED))
    rows.append({"Model": "Logistic Regression", "Setting": "L2, no class weights", "Complexity": C,
                 "Train_ROC_AUC": tr, "Validation_ROC_AUC": va, "Validation_SD": sd})
    print(rows[-1], flush=True)
res = pd.DataFrame(rows)
res["Gap"] = res["Train_ROC_AUC"] - res["Validation_ROC_AUC"]
res.round(4).to_csv(OUT / "s6_complexity_curves.csv", index=False)

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
dt = res[res["Model"] == "Decision Tree"]
xlab = [str(d) for d in depths]
for leaf, ls in ((1, "-"), (25, "--")):
    s = dt[dt["Setting"] == f"min_samples_leaf={leaf}"]
    a.plot(xlab, s["Train_ROC_AUC"], ls, color="#d95f02", marker="o", ms=4, label=f"Train (leaf={leaf})")
    a.plot(xlab, s["Validation_ROC_AUC"], ls, color="#1f4e78", marker="o", ms=4, label=f"Validation (leaf={leaf})")
a.axvline(xlab.index("12"), color="gray", ls=":", lw=1.2, label="T08 choice: depth 12, leaf 25")
a.set_xlabel("max_depth ('None' = grown until pure)"); a.set_ylabel("ROC-AUC (grouped 5-fold CV)")
a.set_title("(a) Decision tree: depth vs ROC-AUC", fontweight="bold"); a.grid(alpha=0.3); a.legend(fontsize=8)
lr = res[res["Model"] == "Logistic Regression"]
b.semilogx(lr["Complexity"].astype(float), lr["Train_ROC_AUC"], color="#d95f02", marker="o", label="Train")
b.semilogx(lr["Complexity"].astype(float), lr["Validation_ROC_AUC"], color="#1f4e78", marker="o", label="Validation")
b.axvline(0.1, color="gray", ls=":", lw=1.2, label="Chosen C = 0.1")
b.set_xlabel("C (larger = weaker L2 penalty)"); b.set_ylabel("ROC-AUC (grouped 5-fold CV)")
b.set_title("(b) Logistic regression: C vs ROC-AUC", fontweight="bold"); b.grid(alpha=0.3); b.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig_s6_complexity_curves_300dpi.png", dpi=300, facecolor="white")
