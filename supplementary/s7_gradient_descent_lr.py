"""Logistic regression fitted by plain batch gradient descent, as in the course's LR Lab.

Same training matrix as the LR notebook (Member 2's encoded X_train) and the same objective as
scikit-learn's L2-penalised logistic regression with C = 0.1 and an unpenalised intercept:
    mean log loss + ||w||^2 / (2 * C * n)
The result is compared with scikit-learn's lbfgs solution of that objective and with the committed
LR test predictions (liblinear, which also penalises the intercept slightly).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from _common import OUT, load_encoded, load_predictions, load_raw

Xtr, Xte = load_encoded()
_, _, ytr, yte = load_raw()
n, p = Xtr.shape
C = 0.1
lam = 1.0 / (C * n)
sigmoid = lambda z: 1.0 / (1.0 + np.exp(-z))

w, b = np.zeros(p), 0.0
lr_rate, iters = 1.0, 40000
history = []
for it in range(iters):
    prob = sigmoid(Xtr @ w + b)
    err = prob - ytr
    grad_w = Xtr.T @ err / n + lam * w
    grad_b = err.mean()
    w -= lr_rate * grad_w
    b -= lr_rate * grad_b
    if it % 200 == 0 or it == iters - 1:
        obj = log_loss(ytr, np.clip(prob, 1e-12, 1 - 1e-12)) + 0.5 * lam * (w @ w)
        history.append((it, obj, float(np.sqrt(grad_w @ grad_w + grad_b ** 2))))

ref = LogisticRegression(solver="lbfgs", C=C, max_iter=10000, tol=1e-10).fit(Xtr, ytr)
p_gd, p_ref = sigmoid(Xte @ w + b), ref.predict_proba(Xte)[:, 1]
p_committed, _ = load_predictions("lr")
obj = lambda ww, bb: log_loss(ytr, sigmoid(Xtr @ ww + bb)) + 0.5 * lam * (ww @ ww)
summary = pd.DataFrame([
    {"Fit": "Batch gradient descent (this script)", "Objective": obj(w, b), "Test_ROC_AUC": roc_auc_score(yte, p_gd)},
    {"Fit": "scikit-learn lbfgs, same objective", "Objective": obj(ref.coef_[0], ref.intercept_[0]), "Test_ROC_AUC": roc_auc_score(yte, p_ref)},
    {"Fit": "Committed LR model (liblinear)", "Objective": np.nan, "Test_ROC_AUC": roc_auc_score(yte, p_committed)},
])
summary["Max_abs_coef_diff_vs_lbfgs"] = [float(np.abs(w - ref.coef_[0]).max()), 0.0, np.nan]
summary["Corr_test_prob_vs_committed"] = [np.corrcoef(p_gd, p_committed)[0, 1], np.corrcoef(p_ref, p_committed)[0, 1], 1.0]
summary["Max_abs_test_prob_diff_vs_committed"] = [np.abs(p_gd - p_committed).max(), np.abs(p_ref - p_committed).max(), 0.0]
summary.round(6).to_csv(OUT / "s7_gradient_descent_lr.csv", index=False)
h = pd.DataFrame(history, columns=["Iteration", "Objective", "Gradient_norm"])
h.to_csv(OUT / "s7_gradient_descent_history.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(h["Iteration"], h["Objective"], color="#1f4e78", lw=2, label="Gradient descent")
ax.axhline(summary.loc[1, "Objective"], color="#d95f02", ls="--", label="lbfgs optimum")
ax.set_xlabel("Iteration"); ax.set_ylabel("Penalised mean log loss (training)")
ax.set_title("Logistic regression by gradient descent (learning rate 1.0)", fontweight="bold")
ax.set_ylim(summary.loc[1, "Objective"] - 0.01, h["Objective"].iloc[0] + 0.01)
ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "fig_s7_gradient_descent_300dpi.png", dpi=300, facecolor="white")
print(summary.round(6).to_string(index=False))
print(h.tail(3).to_string(index=False))
