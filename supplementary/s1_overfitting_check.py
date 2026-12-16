"""Overfitting check: ROC-AUC and F1 on the training data, in cross-validation and on the test set.

DT and RF are refit with the hyperparameters chosen in T08. Run with scikit-learn 1.6.1 (the version
used for T08) so that the refit models reproduce dt_predictions.csv and rf_predictions.csv exactly;
the script checks this and reports it.
"""
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from _common import OUT, SEED, load_encoded, load_predictions, load_raw, run_info

Xtr_raw, Xte_raw, ytr, yte = load_raw()
Xtr, Xte = load_encoded()
lr_info, t8 = run_info()
rows = []

# LR is refit with the chosen settings (C=0.1, L2, no class weights); liblinear with L2 is deterministic
lr = LogisticRegression(solver="liblinear", max_iter=5000, random_state=SEED, **{k: (None if v == "None" else v) for k, v in lr_info["best_params"].items()}).fit(Xtr, ytr)
p_te_file, _ = load_predictions("lr")
t = lr_info["t_F1_exact"]
p_tr, p_te = lr.predict_proba(Xtr)[:, 1], lr.predict_proba(Xte)[:, 1]
rows.append({"Model": "Logistic Regression", "Train_ROC_AUC": roc_auc_score(ytr, p_tr),
             "CV_ROC_AUC": lr_info["cv_best_roc_auc"], "Test_ROC_AUC": roc_auc_score(yte, p_te_file),
             "Train_F1_cancel": f1_score(ytr, p_tr >= t), "Test_F1_cancel": f1_score(yte, p_te_file >= t),
             "Refit_matches_test_file": bool(np.allclose(p_te, p_te_file, atol=1e-6))})

for name, key, cls in [("Decision Tree", "dt", DecisionTreeClassifier), ("Random Forest", "rf", RandomForestClassifier)]:
    params = dict(t8[f"{key}_best_params"])
    if key == "rf":
        params["n_jobs"] = -1
    model = cls(random_state=SEED, **params).fit(Xtr, ytr)
    p_tr = model.predict_proba(Xtr)[:, 1]
    p_te_file, _ = load_predictions(key)
    p_te = model.predict_proba(Xte)[:, 1]
    t = t8[f"{key}_t_F1"]
    rows.append({"Model": name, "Train_ROC_AUC": roc_auc_score(ytr, p_tr), "CV_ROC_AUC": t8[f"{key}_cv_roc_auc"],
                 "Test_ROC_AUC": roc_auc_score(yte, p_te_file),
                 "Train_F1_cancel": f1_score(ytr, p_tr >= t), "Test_F1_cancel": f1_score(yte, p_te_file >= t),
                 "Refit_matches_test_file": bool(np.allclose(p_te, p_te_file, atol=1e-6))})

out = pd.DataFrame(rows)
out["Train_minus_Test_AUC"] = out["Train_ROC_AUC"] - out["Test_ROC_AUC"]
out = out.round(4)
out["sklearn_version"] = sklearn.__version__
out.to_csv(OUT / "s1_overfitting_check.csv", index=False)
print(out.to_string(index=False))
