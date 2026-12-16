"""Sensitivity of the three models to the rows the team decided to keep.

Team decision: keep the 31,994 repeated rows (handled by the group-aware split) and keep the 180
zero-guest bookings and the one negative-ADR booking, recording them as a limitation. This script
checks whether those decisions change the results. Hyperparameters and thresholds are NOT re-tuned:
each model keeps the settings chosen in the main analysis, so only the training rows change.

  Baseline : full training set (95,605 rows)                     - refit here with the same pipeline
  A        : training set without the 181 anomalous rows         - evaluated on the test set without them
  B        : training set without repeated rows (first copy kept) - evaluated on the full test set and
                                                                    on the test set without repeated rows
Preprocessing is refit on each training set (T05.build_fold_preprocessor). Needs the original
hotel_bookings.csv (Antonio et al., 2019a): pass its path as the first argument, or place it in the
repository root. Run from the repository root.
"""
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from _common import CAT, M2, OUT, ROOT, SEED, load_raw, run_info

sys.path.insert(0, str(ROOT))
import T05_evaluation_framework as T05  # noqa: E402

raw_path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "hotel_bookings.csv"
raw = pd.read_csv(raw_path)
assert len(raw) == 119390, "expected the original 119,390-row file"
Xtr, Xte, ytr, yte = load_raw()
for X in (Xtr, Xte):
    X[CAT] = X[CAT].astype("object")
ids = pd.read_csv(M2 / "split_row_ids.csv")
tr_idx = ids.loc[ids.split == "train", "original_row_index_zero_based"].to_numpy()
te_idx = ids.loc[ids.split == "test", "original_row_index_zero_based"].to_numpy()
assert (raw.iloc[tr_idx]["lead_time"].to_numpy() == Xtr["lead_time"].to_numpy()).all(), "row order does not match the split"
assert (raw.iloc[te_idx]["lead_time"].to_numpy() == Xte["lead_time"].to_numpy()).all()

zero_guest = ((raw.adults == 0) & (raw.children.fillna(0) == 0) & (raw.babies == 0)).to_numpy()
anomalous = zero_guest | (raw.adr < 0).to_numpy()
repeated = raw.duplicated(keep="first").to_numpy()
print(f"anomalous rows: {anomalous.sum()} (zero-guest {zero_guest.sum()}, negative ADR {(raw.adr < 0).sum()}); repeated rows: {repeated.sum()}")

lr_info, t8 = run_info()
models = {
    "Logistic Regression": (LogisticRegression(solver="liblinear", max_iter=5000, random_state=SEED,
                            **{k: (None if v == "None" else v) for k, v in lr_info["best_params"].items()}), lr_info["t_F1_exact"]),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED, **t8["dt_best_params"]), t8["dt_t_F1"]),
    "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1, **t8["rf_best_params"]), t8["rf_t_F1"]),
}
variants = {"Baseline": np.ones(len(tr_idx), bool), "A: no anomalous rows": ~anomalous[tr_idx],
            "B: no repeated rows": ~repeated[tr_idx]}
test_sets = {"Full test": np.ones(len(te_idx), bool), "Test without anomalous rows": ~anomalous[te_idx],
             "Test without repeated rows": ~repeated[te_idx]}
plan = {"Baseline": list(test_sets), "A: no anomalous rows": ["Test without anomalous rows"],
        "B: no repeated rows": ["Full test", "Test without repeated rows"]}

rows = []
for mname, (est, t) in models.items():
    for vname, keep in variants.items():
        pipe = Pipeline([("pre", T05.build_fold_preprocessor()), ("clf", clone(est))])
        pipe.fit(Xtr[keep], ytr[keep])
        p = pipe.predict_proba(Xte)[:, 1]
        for tname in plan[vname]:
            m = test_sets[tname]
            rows.append({"Model": mname, "Training_rows": vname, "N_train": int(keep.sum()), "Test_rows": tname,
                         "N_test": int(m.sum()), "ROC_AUC": roc_auc_score(yte[m], p[m]),
                         "PR_AUC": average_precision_score(yte[m], p[m]), "F1_cancel_at_main_threshold": f1_score(yte[m], p[m] >= t)})
        print(rows[-1], flush=True)
res = pd.DataFrame(rows)
base = res[res.Training_rows == "Baseline"].set_index(["Model", "Test_rows"])["ROC_AUC"]
res["ROC_AUC_change_vs_baseline_same_test"] = [r.ROC_AUC - base[(r.Model, r.Test_rows)] for r in res.itertuples()]
res.round(4).to_csv(OUT / "s8_anomaly_duplicate_sensitivity.csv", index=False)
print(res.round(4).to_string(index=False))
