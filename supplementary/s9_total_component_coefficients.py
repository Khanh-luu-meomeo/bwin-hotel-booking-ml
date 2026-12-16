"""How to read the LR coefficients of total_nights / total_guests and their components.

total_nights = stays_in_weekend_nights + stays_in_week_nights exactly, and total_guests =
adults + children + babies (except 3 rows where children is missing). The regularised LR keeps
all seven inputs, so its individual coefficients are not identified: the L2 penalty splits a shared
effect between a total and its parts. This script shows that, and reports the combined effect of
one more night or one more guest in natural units, which is what can be interpreted.
Interpretation in the paper should use these combined effects or the statsmodels model in
Table 4 (which uses total_nights alone), not the separate sklearn coefficients.
"""
import joblib
import numpy as np
import pandas as pd

from _common import M2, OUT, ROOT, load_raw

Xtr, _, _, _ = load_raw()
names = pd.read_csv(M2 / "feature_names.csv")["feature_name"].str.replace("num__", "", regex=False).tolist()
model = joblib.load(ROOT / "member1_lr_results" / "lr_final_model.joblib")
coef = dict(zip(names, model.coef_.ravel()))
sd = {c: Xtr[c].fillna(Xtr[c].median()).std(ddof=0) for c in
      ["stays_in_weekend_nights", "stays_in_week_nights", "total_nights", "adults", "children", "babies", "total_guests"]}
per_unit = {c: coef[c] / sd[c] for c in sd}  # inputs are standardised, so coef / SD = change in log-odds per 1 unit

checks = pd.DataFrame([
    {"Check": "total_nights equals weekend + week nights", "Share_of_training_rows": (Xtr.total_nights == Xtr.stays_in_weekend_nights + Xtr.stays_in_week_nights).mean()},
    {"Check": "total_guests equals adults + children + babies", "Share_of_training_rows": (Xtr.total_guests == Xtr.adults + Xtr.children.fillna(0) + Xtr.babies).mean()},
])
rows = []
for comp, total in [("stays_in_weekend_nights", "total_nights"), ("stays_in_week_nights", "total_nights"),
                    ("adults", "total_guests"), ("children", "total_guests"), ("babies", "total_guests")]:
    combined = per_unit[comp] + per_unit[total]
    rows.append({"One_more_unit_of": comp, "Also_raises": total,
                 "Coef_component_per_SD": coef[comp], "Coef_total_per_SD": coef[total],
                 "Log_odds_per_unit_component_alone": per_unit[comp], "Log_odds_per_unit_total_alone": per_unit[total],
                 "Combined_log_odds_per_unit": combined, "Combined_odds_ratio_per_unit": np.exp(combined)})
eff = pd.DataFrame(rows)
sm = pd.read_csv(ROOT / "member1_lr_results" / "statsmodels_odds_ratios_ci.csv", index_col=0)
ref = sm.loc["total_nights"]
checks.round(5).to_csv(OUT / "s9_total_component_checks.csv", index=False)
eff.round(4).to_csv(OUT / "s9_total_component_effects.csv", index=False)
print(checks.round(5).to_string(index=False)); print()
print(eff.round(4).to_string(index=False)); print()
print(f"statsmodels Table 4, total_nights alone: OR {ref['OR']} [{ref['CI_2.5%']}, {ref['CI_97.5%']}] per night")
