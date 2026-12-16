"""Check of the logistic regression assumption that lead_time is linear in the log-odds.

Same terms as the statsmodels model in the LR notebook (training data only). The linear lead_time
term is compared with a natural cubic spline (4 df) by a likelihood-ratio test and AIC, and the
empirical log-odds by lead_time decile is plotted next to the fitted linear and spline curves.
"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from _common import CAT, OUT, SEED, load_raw

Xtr, Xte, ytr, yte = load_raw()
d = Xtr.assign(is_canceled=ytr)
d = d[d["market_segment"] != "Undefined"].copy()
d["lead_time_100"] = d["lead_time"] / 100
rest = ("C(deposit_type, Treatment('No Deposit')) + C(hotel) + C(market_segment, Treatment('Direct'))"
        " + C(customer_type, Treatment('Transient')) + previous_cancellations + previous_bookings_not_canceled"
        " + is_repeated_guest + total_nights")
m_lin = smf.logit(f"is_canceled ~ lead_time_100 + {rest}", data=d).fit(disp=0, maxiter=200)
m_spl = smf.logit(f"is_canceled ~ cr(lead_time, df=4) + {rest}", data=d).fit(disp=0, maxiter=200)
lr_stat = 2 * (m_spl.llf - m_lin.llf)
df_diff = m_spl.df_model - m_lin.df_model
res = pd.DataFrame([{"Model": "lead_time linear", "LogLik": m_lin.llf, "AIC": m_lin.aic, "Params": m_lin.df_model + 1},
                    {"Model": "lead_time spline (cr, 4 df)", "LogLik": m_spl.llf, "AIC": m_spl.aic, "Params": m_spl.df_model + 1}])
res["LR_test_vs_linear"] = ["", f"chi2={lr_stat:.1f}, df={df_diff:.0f}, p={stats.chi2.sf(lr_stat, df_diff):.2g}"]
res.round(2).to_csv(OUT / "s3_lead_time_linearity.csv", index=False)

# Figure: empirical log-odds by decile and the two fitted partial curves (other terms at their means)
d["decile"] = pd.qcut(d["lead_time"], 10, duplicates="drop")
emp = d.groupby("decile", observed=True).agg(lt=("lead_time", "median"), rate=("is_canceled", "mean"))
emp["logit"] = np.log(emp["rate"] / (1 - emp["rate"]))
grid = pd.DataFrame({"lead_time": np.linspace(0, d["lead_time"].quantile(0.99), 200)})
grid["lead_time_100"] = grid["lead_time"] / 100
base = d.iloc[[0]].drop(columns=["lead_time", "lead_time_100"])
for c in base.columns:
    base[c] = d[c].mode()[0]
g = grid.assign(**{c: base[c].iloc[0] for c in base.columns})
xb_lin = np.log(m_lin.predict(g) / (1 - m_lin.predict(g)))
xb_spl = np.log(m_spl.predict(g) / (1 - m_spl.predict(g)))
shift_lin = emp["logit"].mean() - np.interp(emp["lt"], grid["lead_time"], xb_lin).mean()
shift_spl = emp["logit"].mean() - np.interp(emp["lt"], grid["lead_time"], xb_spl).mean()
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.scatter(emp["lt"], emp["logit"], color="black", zorder=3, label="Observed log-odds by lead_time decile")
ax.plot(grid["lead_time"], xb_lin + shift_lin, color="#1f4e78", lw=2, label="Fitted: linear lead_time")
ax.plot(grid["lead_time"], xb_spl + shift_spl, color="#d95f02", lw=2, ls="--", label="Fitted: spline lead_time")
ax.set_xlabel("Lead time (days)"); ax.set_ylabel("Log-odds of cancellation")
ax.set_title("Is lead_time linear in the log-odds? (training data)", fontweight="bold")
ax.legend(fontsize=8.5, frameon=True); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "fig_s3_lead_time_linearity_300dpi.png", dpi=300, facecolor="white")

# Does a spline for lead_time change the predictive model? Same inputs, C=0.1, L2, liblinear as the LR notebook.
def lr_pipe(spline):
    num = [c for c in Xtr.columns if c not in CAT and (c != "lead_time" or not spline)]
    parts = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
             ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                               ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT)]
    if spline:
        parts.append(("lt", Pipeline([("imp", SimpleImputer(strategy="median")),
                                      ("spl", SplineTransformer(n_knots=5, degree=3)), ("sc", StandardScaler())]), ["lead_time"]))
    return Pipeline([("pre", ColumnTransformer(parts)),
                     ("lr", LogisticRegression(solver="liblinear", C=0.1, penalty="l2", max_iter=5000, random_state=SEED))])
A, B = Xtr.copy(), Xte.copy()
A[CAT] = A[CAT].astype("object"); B[CAT] = B[CAT].astype("object")
groups = pd.factorize(pd.util.hash_pandas_object(Xtr.astype(str), index=False))[0]
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_auc, test_auc = {}, {}
for name, spline in [("linear lead_time", False), ("spline lead_time", True)]:
    sc = cross_val_score(lr_pipe(spline), A, ytr, groups=groups, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_auc[name] = f"{sc.mean():.4f} +/- {sc.std():.4f}"
    test_auc[name] = round(roc_auc_score(yte, lr_pipe(spline).fit(A, ytr).predict_proba(B)[:, 1]), 4)
res["CV_ROC_AUC_sklearn_LR (train, grouped 5-fold)"] = [cv_auc["linear lead_time"], cv_auc["spline lead_time"]]
res["Test_ROC_AUC_sklearn_LR"] = [test_auc["linear lead_time"], test_auc["spline lead_time"]]
res.round(2).to_csv(OUT / "s3_lead_time_linearity.csv", index=False)
print(res.round(4).to_string(index=False))
print("Note: observed points are unadjusted; fitted curves hold the other terms at their most common value and are shifted to the same mean for display.")
