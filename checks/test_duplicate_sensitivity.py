"""Sensitivity of test metrics to repeated booking profiles.

The split keeps identical input profiles on one side, so there is no train/test
overlap. Inside the test set, however, many bookings share a profile (mostly group
bookings). This script recomputes the metrics of every model on:
  all      every test row (as in Table 3)
  dedup    one row per profile (the first occurrence)
  dedup_no_nonrefund  one row per profile, Non Refund bookings removed

Run from the repository root:  python checks/test_duplicate_sensitivity.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
X = pd.read_csv(ROOT / "member2_preprocessing_results" / "X_test_raw.csv", low_memory=False)
y = pd.read_csv(ROOT / "member2_preprocessing_results" / "y_test.csv")["is_canceled"].to_numpy()
profile = pd.util.hash_pandas_object(X.astype(str), index=False)
first = ~profile.duplicated().to_numpy()
in_dup_group = profile.duplicated(keep=False).to_numpy()
non_refund = (X["deposit_type"] == "Non Refund").to_numpy()

subsets = {"all": np.ones(len(y), bool), "dedup": first, "dedup_no_nonrefund": first & ~non_refund}
rows = []
for name, file in [("Logistic Regression", "lr"), ("Decision Tree", "dt"), ("Random Forest", "rf")]:
    d = pd.read_csv(ROOT / "outputs" / "predictions" / f"{file}_predictions.csv")
    assert (d["y_true"].to_numpy() == y).all()
    p, yp = d["y_prob"].to_numpy(), d["y_pred"].to_numpy()
    for s, m in subsets.items():
        rows.append({"Model": name, "Subset": s, "n": int(m.sum()), "Cancel_rate": round(y[m].mean(), 4),
                     "ROC_AUC": round(roc_auc_score(y[m], p[m]), 4),
                     "PR_AUC": round(average_precision_score(y[m], p[m]), 4),
                     "Precision_1": round(precision_score(y[m], yp[m]), 4),
                     "Recall_1": round(recall_score(y[m], yp[m]), 4),
                     "F1_1": round(f1_score(y[m], yp[m]), 4),
                     "F1_macro": round(f1_score(y[m], yp[m], average="macro"), 4)})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "checks" / "test_duplicate_sensitivity.csv", index=False)
print(f"Test rows {len(y):,}; unique profiles {first.sum():,}; rows in duplicate groups {in_dup_group.sum():,} "
      f"({in_dup_group.mean():.1%}); Non Refund rows inside duplicate groups {in_dup_group[non_refund].mean():.1%}")
print(out.to_string(index=False))
