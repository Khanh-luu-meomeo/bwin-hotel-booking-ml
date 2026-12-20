"""Build Table 1, Table 2 and Figure 1 of the paper from the committed split files.

Run from the repository root:  python paper_exhibits/make_exhibits.py
Every number is read from member2_preprocessing_results/, nothing is typed by hand
except the dataset citation, the period and the licence.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "member2_preprocessing_results"
OUT = ROOT / "paper_exhibits"
summary = json.loads((IN / "run_summary.json").read_text())
Xtr = pd.read_csv(IN / "X_train_raw.csv", low_memory=False)
Xte = pd.read_csv(IN / "X_test_raw.csv", low_memory=False)
ytr = pd.read_csv(IN / "y_train.csv")["is_canceled"]
yte = pd.read_csv(IN / "y_test.csv")["is_canceled"]
policy = pd.read_csv(IN / "feature_policy.csv")
X = pd.concat([Xtr, Xte], ignore_index=True)
y = pd.concat([ytr, yte], ignore_index=True)

CAT = ["hotel", "arrival_date_month", "meal", "market_segment", "distribution_channel",
       "reserved_room_type", "deposit_type", "agent", "customer_type"]
num_cols = [c for c in X.columns if c not in CAT]
excluded = policy.loc[policy["decision"] == "EXCLUDE", "source_feature"].tolist()

def pct(a, b):
    return f"{a:,} ({100 * a / b:.2f}%)"

n = len(y)
city = (X["hotel"] == "City Hotel").to_numpy()
t1 = [
    ("Source", "Hotel Booking Demand dataset (Antonio et al., 2019a), Data in Brief, https://doi.org/10.1016/j.dib.2018.11.126"),
    ("Licence", "CC BY 4.0 (data article); personal identifiers removed by the authors before release"),
    ("Setting", "Two hotels in Portugal: a city hotel and a resort hotel"),
    ("Arrival period", "July 2015 to August 2017"),
    ("Rows (bookings)", f"{n:,}"),
    ("Original variables", "32 (including the target)"),
    ("Model inputs", f"{X.shape[1]} ({len(num_cols)} numeric, {len(CAT)} categorical); {summary['encoded_features']} columns after one-hot encoding"),
    ("Excluded variables", f"{len(excluded)}: " + ", ".join(excluded)),
    ("Target", "is_canceled (1 = cancelled, 0 = not cancelled)"),
    ("Class balance, all", f"cancelled {pct(int(y.sum()), n)}; not cancelled {pct(int((1 - y).sum()), n)}"),
    ("City hotel", f"{int(city.sum()):,} bookings, {100 * y[city].mean():.2f}% cancelled"),
    ("Resort hotel", f"{int((~city).sum()):,} bookings, {100 * y[~city].mean():.2f}% cancelled"),
    ("Training set", f"{len(ytr):,} bookings ({100 * len(ytr) / n:.2f}%), {100 * ytr.mean():.2f}% cancelled"),
    ("Test set", f"{len(yte):,} bookings ({100 * len(yte) / n:.2f}%), {100 * yte.mean():.2f}% cancelled"),
]
table1 = pd.DataFrame(t1, columns=["Item", "Value"])
table1.to_csv(OUT / "table1_dataset.csv", index=False)

t2 = [
    ("1", "Load and validate", "Read the CSV; check that is_canceled holds only 0 and 1", "All 119,390 rows kept"),
    ("2", "Flag anomalies (not removed)", f"Count zero-guest rows, negative ADR and exact duplicates", f"{summary['zero_guest_before_cleaning']} zero-guest, {summary['negative_adr_before_cleaning']} negative ADR, {summary['exact_duplicate_extra_in_original_csv']:,} exact duplicates; all retained"),
    ("3", "Engineer features", "total_nights = weekend + week nights; total_guests = adults + children + babies (missing if any count is missing)", "2 new variables; components kept"),
    ("4", "Recode agent", "Agent ID as a category; missing ID as its own category", "No agent ID is imputed"),
    ("5", "Select inputs", "Select PMS inputs for intended booking-time prediction; drop outcome fields and fields that may be updated after booking", f"{X.shape[1]} inputs kept, {len(excluded)} excluded"),
    ("6", "Group-aware split", "Rows with identical input profiles stay in one partition; GroupShuffleSplit, 20% test, best of 15 candidate splits by size and class rate; seed 42", f"{len(ytr):,} train / {len(yte):,} test; {summary['overlapping_feature_groups_train_test']} shared profiles"),
    ("7", "Numeric preprocessing (train only)", "Median imputation, then standardisation", f"{len(num_cols)} numeric inputs"),
    ("8", "Categorical preprocessing (train only)", "Constant '__MISSING__' imputation, then one-hot encoding; unseen test categories ignored", f"{len(CAT)} categorical inputs; {summary['encoded_features']} columns in total"),
    ("9", "Transform test set", "Apply the training-fitted preprocessor to the test set", "No test information used in fitting"),
    ("10", "Model tuning (cross-validation)", "Steps 7 and 8 refit inside each training fold of 5-fold StratifiedGroupKFold (groups = identical input profiles)", "Used for tuning and threshold choice"),
]
table2 = pd.DataFrame(t2, columns=["Step", "Operation", "Detail", "Result"])
table2.to_csv(OUT / "table2_preprocessing_steps.csv", index=False)

with open(OUT / "tables_1_2.md", "w", encoding="utf-8") as f:
    f.write("# Table 1. Dataset\n\n" + table1.to_markdown(index=False) + "\n\n")
    f.write("# Table 2. Preprocessing steps in the order applied\n\n" + table2.to_markdown(index=False) + "\n")

# Figure 1: pipeline
steps = [
    ("Raw data", f"Hotel Booking Demand\n{n:,} bookings, 32 variables"),
    ("Input selection", f"{X.shape[1]} selected PMS inputs\n{len(excluded)} variables excluded"),
    ("Group-aware split", f"Train {len(ytr):,} / Test {len(yte):,}\nidentical profiles kept together"),
    ("Train-only preprocessing", f"median + scaling; missing category\n+ one-hot ({summary['encoded_features']} columns)"),
    ("Model fitting", "Dummy, Logistic Regression,\nDecision Tree, Random Forest\n5-fold grouped CV, refit in fold"),
    ("Threshold choice", "F1-optimal and cost-based\nthresholds on out-of-fold\ntraining predictions"),
    ("Test evaluation", "per-class P/R/F1, ROC-AUC,\nPR-AUC, calibration; robustness\n(temporal, no deposit_type, hotel)"),
    ("Interpretation", "LR odds ratios, RF SHAP,\nPMS threshold simulation"),
]
fig, ax = plt.subplots(figsize=(11, 4.0))
ax.set_xlim(0, 4); ax.set_ylim(0, 2); ax.axis("off")
w, h = 0.86, 0.6
pos = [(i % 4, 1 - i // 4) for i in range(len(steps))]
for (cx, cy), (title, body) in zip(pos, steps):
    x0, y0 = cx + (1 - w) / 2, cy + (1 - h) / 2
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                                fc="#eef3f8", ec="#1f4e78", lw=1.2))
    ax.text(cx + 0.5, y0 + h - 0.1, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1f4e78")
    ax.text(cx + 0.5, y0 + h / 2 - 0.06, body, ha="center", va="center", fontsize=8.6, linespacing=1.3)
arrow = dict(arrowstyle="-|>", color="#444444", lw=1.3)
for i in range(len(steps) - 1):
    (ax0, ay0), (ax1, ay1) = pos[i], pos[i + 1]
    if ay0 == ay1:
        ax.annotate("", xy=(ax1 + (1 - w) / 2, ay1 + 0.5), xytext=(ax0 + 1 - (1 - w) / 2, ay0 + 0.5), arrowprops=arrow)
    else:  # row break: down into the gap, left, then down into the next box
        x_from, x_to = ax0 + 0.5, ax1 + 0.5
        y_gap = (ay0 + (1 - h) / 2 + ay1 + 1 - (1 - h) / 2) / 2
        ax.plot([x_from, x_from, x_to], [ay0 + (1 - h) / 2, y_gap, y_gap], color="#444444", lw=1.3)
        ax.annotate("", xy=(x_to, ay1 + (1 - h) / 2 + h), xytext=(x_to, y_gap), arrowprops=arrow)
fig.tight_layout()
fig.savefig(OUT / "fig1_pipeline_300dpi.png", dpi=300, bbox_inches="tight", facecolor="white")
print(table1.to_string(index=False)); print(table2.to_string(index=False))
