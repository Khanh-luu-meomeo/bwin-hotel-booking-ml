"""Paired bootstrap of the differences between models on the test set (2,000 resamples, seed 42).

Each resample draws the same test rows for every model, so the differences are paired. Done on all
test rows (as in Table 3) and on one row per repeated input profile (see checks/).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from _common import OUT, SEED, load_predictions, load_raw

_, Xte, _, y = load_raw()
first = ~pd.util.hash_pandas_object(Xte.astype(str), index=False).duplicated().to_numpy()
models = {k: load_predictions(k) for k in ("lr", "dt", "rf")}
pairs = [("rf", "lr"), ("dt", "lr"), ("rf", "dt")]
label = {"lr": "LR", "dt": "DT", "rf": "RF"}
metrics = {"ROC_AUC": lambda yy, p, yp: roc_auc_score(yy, p), "PR_AUC": lambda yy, p, yp: average_precision_score(yy, p),
           "F1_cancel": lambda yy, p, yp: f1_score(yy, yp), "F1_macro": lambda yy, p, yp: f1_score(yy, yp, average="macro")}
rows = []
for subset, mask in [("all test rows", np.ones(len(y), bool)), ("one row per profile", first)]:
    idx_all = np.flatnonzero(mask)
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(idx_all, size=idx_all.size, replace=True) for _ in range(2000)]
    for mname, f in metrics.items():
        point = {k: f(y[idx_all], models[k][0][idx_all], models[k][1][idx_all]) for k in models}
        boot = {k: np.array([f(y[i], models[k][0][i], models[k][1][i]) for i in draws]) for k in models}
        for a, b in pairs:
            diff = boot[a] - boot[b]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            rows.append({"Subset": subset, "Metric": mname, "Comparison": f"{label[a]} - {label[b]}",
                         "Difference": round(point[a] - point[b], 4), "CI_2.5%": round(lo, 4), "CI_97.5%": round(hi, 4),
                         "Share_of_resamples_above_0": round(float((diff > 0).mean()), 4)})
out = pd.DataFrame(rows)
out.to_csv(OUT / "s4_model_comparison_bootstrap.csv", index=False)
print(out.to_string(index=False))
