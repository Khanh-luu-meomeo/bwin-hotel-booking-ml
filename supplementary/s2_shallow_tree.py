"""Illustrative depth-3 decision tree, fitted on the training data only.

This tree is NOT the Decision Tree in Table 3 (depth 12, 288 leaves). It exists so that the
first splits can be read and discussed, as in the course's decision tree lab. Numeric inputs are
left unscaled so that the split values are in the original units (trees do not need scaling).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from _common import CAT, OUT, SEED, load_raw

Xtr, Xte, ytr, yte = load_raw()
for X in (Xtr, Xte):
    X[CAT] = X[CAT].astype("object")
num = [c for c in Xtr.columns if c not in CAT]
pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                      ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=200))]), CAT)],
    verbose_feature_names_out=False)
tree = Pipeline([("pre", pre), ("dt", DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=SEED))])
tree.fit(Xtr, ytr)
names = [n.replace("_infrequent_sklearn", "_other") for n in tree.named_steps["pre"].get_feature_names_out()]
dt = tree.named_steps["dt"]
p = tree.predict_proba(Xte)[:, 1]

rules = export_text(dt, feature_names=names, show_weights=True, decimals=1)
(OUT / "s2_shallow_tree_rules.txt").write_text(
    "Depth-3 illustrative tree (training data only). weights = [not cancelled, cancelled] training rows.\n"
    f"Test ROC-AUC {roc_auc_score(yte, p):.4f}; test F1 (cancel, threshold 0.5) {f1_score(yte, p >= 0.5):.4f}\n\n" + rules,
    encoding="utf-8")
imp = pd.Series(dt.feature_importances_, index=names)
imp[imp > 0].sort_values(ascending=False).round(4).rename("Gini_importance").to_csv(OUT / "s2_shallow_tree_importance.csv")

fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(dt, feature_names=names, class_names=["Not cancelled", "Cancelled"], filled=True, rounded=True,
          impurity=True, proportion=True, precision=2, fontsize=9, ax=ax)
ax.set_title("Illustrative decision tree (depth 3, training data only)", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig_s2_shallow_tree_300dpi.png", dpi=300, bbox_inches="tight", facecolor="white")
print((OUT / "s2_shallow_tree_rules.txt").read_text())
