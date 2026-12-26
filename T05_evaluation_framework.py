"""
BWIN Final Assignment | Track 2: Machine Learning
Member 3 | Task T-05: Shared Model Evaluation & Decision-Support Framework
========================================================================
Compatible with preprocessed train/test splits in:
    member2_preprocessing_results/

Provides standardized data loading, leak-free group-aware k-fold
cross-validation (refitting preprocessing inside every training fold),
holdout test evaluation metrics, aligned prediction serialization,
hotel-segment robustness analysis, PMS decision-threshold simulation, and
300-DPI figures.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import io
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/Khanh-luu-meomeo/bwin-hotel-booking-ml/main/member2_preprocessing_results"
)

# Canonical feature allowlist matching Member 2 preprocessing specification
NUMERIC_FEATURES = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "total_nights",
    "total_guests",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "agent",
    "customer_type",
]


def _make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def build_fold_preprocessor(
    numeric_cols: Sequence[str] = NUMERIC_FEATURES,
    categorical_cols: Sequence[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """
    Construct a fresh, unfitted sklearn ColumnTransformer matching Member 2's
    preprocessing pipeline (median imputation + standard scaling for numeric
    columns; '__MISSING__' constant imputation + one-hot encoding for
    categorical columns). Designed to be refit inside each CV training fold.
    """
    numerical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", _make_one_hot_encoder()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numerical, list(numeric_cols)),
            ("cat", categorical, list(categorical_cols)),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


# ---------------------------------------------------------------------------
# 1. SHARED DATA LOADER
# ---------------------------------------------------------------------------
def load_bwin_data(
    data_dir: Union[str, Path] = "member2_preprocessing_results",
    github_raw_base: Optional[str] = DEFAULT_GITHUB_RAW_BASE,
    require_raw: bool = True,
) -> Dict[str, object]:
    """
    Load standardized train/test feature matrices, target labels, raw inputs,
    and encoded feature names from local storage or remote repository URL.
    """
    candidates = [
        Path(data_dir),
        Path("data/member2_preprocessing_results"),
        Path("../member2_preprocessing_results"),
    ]
    local_path = next((p for p in candidates if p.exists()), None)

    if local_path is not None:
        X_train = sparse.load_npz(local_path / "X_train.npz")
        X_test = sparse.load_npz(local_path / "X_test.npz")
        y_train = pd.read_csv(local_path / "y_train.csv")["is_canceled"].to_numpy(dtype=int)
        y_test = pd.read_csv(local_path / "y_test.csv")["is_canceled"].to_numpy(dtype=int)
        feature_names = pd.read_csv(local_path / "feature_names.csv")["feature_name"].tolist()
        X_train_raw = (
            pd.read_csv(local_path / "X_train_raw.csv", low_memory=False)
            if (local_path / "X_train_raw.csv").exists()
            else None
        )
        X_test_raw = (
            pd.read_csv(local_path / "X_test_raw.csv", low_memory=False)
            if (local_path / "X_test_raw.csv").exists()
            else None
        )
    elif github_raw_base:
        base = github_raw_base.rstrip("/")

        def _fetch_bytes(filename: str) -> io.BytesIO:
            url = f"{base}/{filename}"
            with urllib.request.urlopen(url) as resp:
                return io.BytesIO(resp.read())

        X_train = sparse.load_npz(_fetch_bytes("X_train.npz"))
        X_test = sparse.load_npz(_fetch_bytes("X_test.npz"))
        y_train = pd.read_csv(_fetch_bytes("y_train.csv"))["is_canceled"].to_numpy(dtype=int)
        y_test = pd.read_csv(_fetch_bytes("y_test.csv"))["is_canceled"].to_numpy(dtype=int)
        feature_names = pd.read_csv(_fetch_bytes("feature_names.csv"))["feature_name"].tolist()
        try:
            X_train_raw = pd.read_csv(_fetch_bytes("X_train_raw.csv"), low_memory=False)
            X_test_raw = pd.read_csv(_fetch_bytes("X_test_raw.csv"), low_memory=False)
        except Exception:
            X_train_raw, X_test_raw = None, None
    else:
        raise FileNotFoundError(
            f"Preprocessed dataset not found in '{data_dir}'. "
            "Provide a valid local `data_dir` or `github_raw_base` URL."
        )

    if require_raw and (X_train_raw is None or X_test_raw is None):
        raise FileNotFoundError(
            "Raw feature tables (`X_train_raw.csv` and `X_test_raw.csv`) are required "
            "for leak-free group-aware cross-validation and segment evaluation."
        )

    if X_train_raw is not None:
        for col in CATEGORICAL_FEATURES:
            if col in X_train_raw.columns:
                X_train_raw[col] = X_train_raw[col].astype("object")
    if X_test_raw is not None:
        for col in CATEGORICAL_FEATURES:
            if col in X_test_raw.columns:
                X_test_raw[col] = X_test_raw[col].astype("object")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "feature_names": feature_names,
    }


# ---------------------------------------------------------------------------
# 2. LEAK-FREE GROUP-AWARE K-FOLD CROSS-VALIDATION (TRAINING PARTITION ONLY)
# ---------------------------------------------------------------------------
def evaluate_cv_on_train(
    estimator,
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
    model_name: str = "Model",
    preprocessor_template: Optional[ColumnTransformer] = None,
) -> pd.DataFrame:
    """
    Execute leak-free k-fold cross-validation strictly on the training partition.

    Key safeguards:
    1. Requires `X_train_raw` (no silent fallback to ungrouped StratifiedKFold)
       so identical input-feature profiles never split across train/validation folds.
    2. Refits an unfitted preprocessor (imputers, scaler, one-hot encoder) from
       scratch inside each training fold before fitting `estimator`, preventing
       validation-fold statistics from leaking into preprocessing parameters.
    """
    if X_train_raw is None or not isinstance(X_train_raw, pd.DataFrame):
        raise ValueError(
            "`X_train_raw` (unencoded training DataFrame) is required for group-aware "
            "cross-validation and in-fold preprocessing refitting. Do not pass pre-encoded "
            "matrices or fall back to ungrouped StratifiedKFold."
        )

    y_arr = np.asarray(y_train, dtype=int)
    if len(X_train_raw) != len(y_arr):
        raise ValueError(
            f"Row mismatch between X_train_raw ({len(X_train_raw)}) and y_train ({len(y_arr)})."
        )

    X_raw_df = X_train_raw.reset_index(drop=True).copy()
    for col in CATEGORICAL_FEATURES:
        if col in X_raw_df.columns:
            X_raw_df[col] = X_raw_df[col].astype("object")

    groups = pd.util.hash_pandas_object(X_raw_df, index=False).to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    cv_strategy = f"{n_splits}-Fold StratifiedGroupKFold (In-Fold Refit)"

    base_preprocessor = (
        preprocessor_template
        if preprocessor_template is not None
        else build_fold_preprocessor(
            numeric_cols=[c for c in NUMERIC_FEATURES if c in X_raw_df.columns],
            categorical_cols=[c for c in CATEGORICAL_FEATURES if c in X_raw_df.columns],
        )
    )

    fold_records = []
    for fold_idx, (tr_idx, val_idx) in enumerate(
        splitter.split(X_raw_df, y_arr, groups=groups), start=1
    ):
        if len(np.intersect1d(groups[tr_idx], groups[val_idx])) > 0:
            raise RuntimeError(f"Group overlap detected in CV fold {fold_idx}.")

        fold_prep = clone(base_preprocessor)
        X_tr_fold = fold_prep.fit_transform(X_raw_df.iloc[tr_idx])
        X_val_fold = fold_prep.transform(X_raw_df.iloc[val_idx])

        clf = clone(estimator)
        clf.fit(X_tr_fold, y_arr[tr_idx])

        y_val = y_arr[val_idx]
        y_val_prob = clf.predict_proba(X_val_fold)[:, 1]
        y_val_pred = (y_val_prob >= 0.50).astype(int)

        fold_records.append(
            {
                "Fold": fold_idx,
                "Accuracy": accuracy_score(y_val, y_val_pred),
                "Precision": precision_score(y_val, y_val_pred, zero_division=0),
                "Recall": recall_score(y_val, y_val_pred, zero_division=0),
                "F1_Score": f1_score(y_val, y_val_pred, zero_division=0),
                "ROC_AUC": roc_auc_score(y_val, y_val_prob),
                "PR_AUC": average_precision_score(y_val, y_val_prob),
            }
        )

    fold_df = pd.DataFrame(fold_records)
    metrics = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "PR_AUC"]
    summary_rows = []
    for m in metrics:
        mean_val = fold_df[m].mean()
        std_val = fold_df[m].std(ddof=1)
        summary_rows.append(
            {
                "Model": model_name,
                "CV_Strategy": cv_strategy,
                "Metric": m,
                "Mean": round(float(mean_val), 4),
                "Std": round(float(std_val), 4),
                "Mean_Std": f"{mean_val:.4f} +/- {std_val:.4f}",
            }
        )
    return pd.DataFrame(summary_rows)


# ---------------------------------------------------------------------------
# 3. HOLDOUT TEST METRICS & ALIGNED PREDICTION SERIALIZATION
# ---------------------------------------------------------------------------
def evaluate_test_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: Optional[np.ndarray] = None,
    y_prob: Optional[np.ndarray] = None,
    threshold: float = 0.50,
) -> Dict[str, Union[str, float, int]]:
    """
    Compute classification and calibration metrics on the holdout test set.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob, dtype=float)
        y_pred_arr = (
            (y_prob_arr >= threshold).astype(int)
            if y_pred is None
            else np.asarray(y_pred, dtype=int)
        )
    elif y_pred is not None:
        y_pred_arr = np.asarray(y_pred, dtype=int)
        y_prob_arr = None
    else:
        raise ValueError("Provide at least `y_prob` or `y_pred`.")

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"Length mismatch for '{model_name}': y_true ({len(y_true_arr)}) vs y_pred ({len(y_pred_arr)})."
        )

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "Model": model_name,
        "Threshold": round(float(threshold), 2),
        "Accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "Precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "Specificity": round(float(specificity), 4),
        "F1_Score": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4) if y_prob_arr is not None else np.nan,
        "PR_AUC": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4) if y_prob_arr is not None else np.nan,
        "Brier_Score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4) if y_prob_arr is not None else np.nan,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def save_predictions(
    model_slug: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    out_dir: Union[str, Path] = "outputs/predictions",
    test_row_ids: Optional[np.ndarray] = None,
) -> Path:
    """
    Serialize holdout test predictions to CSV using a unified schema:
        ['test_row_id', 'y_true', 'y_pred', 'y_prob']
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    if not (len(y_true_arr) == len(y_pred_arr) == len(y_prob_arr)):
        raise ValueError(
            f"Prediction arrays must share identical length, got "
            f"y_true={len(y_true_arr)}, y_pred={len(y_pred_arr)}, y_prob={len(y_prob_arr)}."
        )

    row_ids = (
        np.arange(len(y_true_arr), dtype=int)
        if test_row_ids is None
        else np.asarray(test_row_ids, dtype=int)
    )
    if len(row_ids) != len(y_true_arr):
        raise ValueError("`test_row_ids` length must match `y_true` length.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    file_path = out_path / f"{model_slug}_predictions.csv"

    df_pred = pd.DataFrame(
        {
            "test_row_id": row_ids,
            "y_true": y_true_arr,
            "y_pred": y_pred_arr,
            "y_prob": np.round(y_prob_arr, 6),
        }
    )
    df_pred.to_csv(file_path, index=False)
    print(f"[Saved] {file_path} ({len(df_pred):,} rows)")
    return file_path


def load_predictions(
    file_path: Union[str, Path],
    expected_y_true: Optional[np.ndarray] = None,
    expected_row_ids: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load standardized predictions saved via `save_predictions` and verify strict
    row-by-row alignment (`test_row_id` and `y_true`) against the holdout test set.
    Returns (y_true, y_pred, y_prob).
    """
    df = pd.read_csv(file_path)
    required = {"test_row_id", "y_true", "y_pred", "y_prob"}
    if not required.issubset(df.columns):
        raise ValueError(f"Prediction file '{file_path}' is missing required columns: {required}")

    row_ids = df["test_row_id"].to_numpy(dtype=int)
    y_true = df["y_true"].to_numpy(dtype=int)
    y_pred = df["y_pred"].to_numpy(dtype=int)
    y_prob = df["y_prob"].to_numpy(dtype=float)

    if len(np.unique(row_ids)) != len(row_ids):
        raise ValueError(f"Duplicate `test_row_id` entries found in '{file_path}'.")

    if expected_row_ids is not None:
        exp_ids = np.asarray(expected_row_ids, dtype=int)
        if not np.array_equal(row_ids, exp_ids):
            raise ValueError(
                f"Row ID alignment mismatch in '{file_path}': `test_row_id` does not match expected holdout order."
            )
    elif expected_y_true is not None:
        default_ids = np.arange(len(expected_y_true), dtype=int)
        if not np.array_equal(row_ids, default_ids):
            raise ValueError(
                f"Row ID alignment mismatch in '{file_path}': expected sequential 0..{len(expected_y_true)-1}."
            )

    if expected_y_true is not None:
        exp_y = np.asarray(expected_y_true, dtype=int)
        if len(y_true) != len(exp_y) or not np.array_equal(y_true, exp_y):
            raise ValueError(
                f"Target label alignment mismatch in '{file_path}': `y_true` does not match holdout `y_test`."
            )

    return y_true, y_pred, y_prob


def verify_predictions_alignment(
    prediction_files: Dict[str, Union[str, Path]],
    y_test: np.ndarray,
    expected_row_ids: Optional[np.ndarray] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Validate that all model prediction CSVs (e.g., LR, RF, XGBoost) share
    identical `test_row_id` ordering and `y_true` labels matching `y_test`.
    Returns {model_name: (y_pred, y_prob)} ready for fair model comparison.
    """
    y_test_arr = np.asarray(y_test, dtype=int)
    exp_ids = (
        np.arange(len(y_test_arr), dtype=int)
        if expected_row_ids is None
        else np.asarray(expected_row_ids, dtype=int)
    )

    aligned_predictions: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for model_name, fpath in prediction_files.items():
        _, y_pred, y_prob = load_predictions(
            fpath, expected_y_true=y_test_arr, expected_row_ids=exp_ids
        )
        aligned_predictions[model_name] = (y_pred, y_prob)

    print(
        f"[Verified Alignment] {len(aligned_predictions)} models aligned on "
        f"{len(y_test_arr):,} identical holdout bookings."
    )
    return aligned_predictions


def build_comparison_table(
    results_list: List[Dict[str, object]],
    save_path: Optional[Union[str, Path]] = "outputs/model_comparison_summary.csv",
) -> pd.DataFrame:
    """
    Aggregate evaluation metric dictionaries across models into a summary table.
    """
    df = pd.DataFrame(results_list)
    if save_path:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"[Saved] Model comparison table -> {out}")
    return df


# ---------------------------------------------------------------------------
# 4. HOTEL-SEGMENT ROBUSTNESS EVALUATION
# ---------------------------------------------------------------------------
def evaluate_by_hotel_segment(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    X_test_raw: pd.DataFrame,
) -> pd.DataFrame:
    """
    Evaluate model performance separately across City Hotel and Resort Hotel segments.
    """
    if "hotel" not in X_test_raw.columns:
        raise ValueError("`X_test_raw` must contain the 'hotel' column.")

    rows = []
    for hotel_type in sorted(X_test_raw["hotel"].dropna().unique()):
        mask = (X_test_raw["hotel"] == hotel_type).to_numpy()
        metrics = evaluate_test_predictions(
            model_name=f"{model_name} ({hotel_type})",
            y_true=np.asarray(y_true)[mask],
            y_pred=np.asarray(y_pred)[mask],
            y_prob=np.asarray(y_prob)[mask],
        )
        metrics["Segment"] = hotel_type
        metrics["Test_Samples"] = int(mask.sum())
        metrics["Actual_Cancel_Rate"] = round(float(np.asarray(y_true)[mask].mean()), 4)
        rows.append(metrics)

    cols = [
        "Segment",
        "Model",
        "Test_Samples",
        "Actual_Cancel_Rate",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "PR_AUC",
    ]
    return pd.DataFrame(rows)[cols]


# ---------------------------------------------------------------------------
# 5. PMS DECISION-THRESHOLD SIMULATOR
# ---------------------------------------------------------------------------
def simulate_decision_thresholds(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Sequence[float] = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80),
    recovered_revenue_per_tp: float = 100.0,
    intervention_cost_per_flag: float = 15.0,
) -> pd.DataFrame:
    """
    Simulate operational trade-offs across cancellation probability thresholds
    to inform Property Management System (PMS) intervention policies.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    n_total = len(y_true_arr)
    n_pos = int(y_true_arr.sum())
    n_neg = n_total - n_pos

    sim_rows = []
    for th in thresholds:
        y_pred_th = (y_prob_arr >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_th, labels=[0, 1]).ravel()
        flagged = tp + fp
        flagged_pct = (flagged / n_total) * 100.0
        recall_pct = (tp / n_pos) * 100.0 if n_pos > 0 else 0.0
        fpr_pct = (fp / n_neg) * 100.0 if n_neg > 0 else 0.0
        precision_pct = (tp / flagged) * 100.0 if flagged > 0 else 0.0
        net_gain_per_1k = (
            (tp * recovered_revenue_per_tp) - (flagged * intervention_cost_per_flag)
        ) / n_total * 1000.0

        sim_rows.append(
            {
                "Model": model_name,
                "Threshold": float(th),  # preserve precision for downstream cost/share calculations
                "Flagged_Bookings_%": round(flagged_pct, 2),
                "Cancellations_Caught_Recall_%": round(recall_pct, 2),
                "False_Alarms_FPR_%": round(fpr_pct, 2),
                "Alert_Precision_%": round(precision_pct, 2),
                "TP_Caught": int(tp),
                "FP_False_Alarms": int(fp),
                "Est_Net_Gain_per_1000_Bookings": round(net_gain_per_1k, 2),
            }
        )
    return pd.DataFrame(sim_rows)


# ---------------------------------------------------------------------------
# 6. 300-DPI VISUALIZATIONS
# ---------------------------------------------------------------------------
def plot_confusion_matrices(
    predictions_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
    y_true: np.ndarray,
    save_path: Optional[Union[str, Path]] = "outputs/figures/confusion_matrices_300dpi.png",
    dpi: int = 300,
    show: bool = True,
):
    """
    Render side-by-side confusion matrices (raw counts and row-normalized rates)
    at 300 DPI.
    """
    n_models = len(predictions_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(5.4 * n_models, 4.5), dpi=dpi)
    if n_models == 1:
        axes = [axes]

    y_true_arr = np.asarray(y_true, dtype=int)
    labels = ["Not Canceled (0)", "Canceled (1)"]

    for ax, (model_name, (y_pred, _)) in zip(axes, predictions_dict.items()):
        cm = confusion_matrix(y_true_arr, np.asarray(y_pred, dtype=int), labels=[0, 1])
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(f"{model_name}", fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
        ax.set_ylabel("Actual Label", fontsize=10, fontweight="bold")

        for i in range(2):
            for j in range(2):
                text_color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({cm_norm[i, j]*100:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10,
                    fontweight="bold",
                )

    fig.subplots_adjust(left=0.08, right=0.88, top=0.82, bottom=0.14, wspace=0.38)
    cbar_ax = fig.add_axes([0.90, 0.16, 0.018, 0.64])
    fig.colorbar(im, cax=cbar_ax, label="Row-Normalized Proportion")
    fig.suptitle(
        f"Confusion Matrices on Holdout Test Set (n = {len(y_true_arr):,})",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )

    if save_path:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"[Saved 300 DPI Figure] {out}")
    if show:
        plt.show()
    plt.close(fig)


def plot_roc_and_pr_curves(
    predictions_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
    y_true: np.ndarray,
    save_path: Optional[Union[str, Path]] = "outputs/figures/roc_pr_curves_300dpi.png",
    dpi: int = 300,
    show: bool = True,
):
    """
    Render side-by-side ROC and Precision-Recall curves at 300 DPI.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    baseline_prevalence = float(y_true_arr.mean())

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=dpi)
    palette = ["#1f4e78", "#d95f02", "#1b9e77", "#7570b3", "#e7298a"]

    for idx, (model_name, (_, y_prob)) in enumerate(predictions_dict.items()):
        color = palette[idx % len(palette)]
        y_prob_arr = np.asarray(y_prob, dtype=float)

        fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
        auc_val = roc_auc_score(y_true_arr, y_prob_arr)
        ax_roc.plot(
            fpr,
            tpr,
            lw=2.1,
            color=color,
            label=f"{model_name} (AUC = {auc_val:.4f})",
        )

        prec, rec, _ = precision_recall_curve(y_true_arr, y_prob_arr)
        ap_val = average_precision_score(y_true_arr, y_prob_arr)
        ax_pr.plot(
            rec,
            prec,
            lw=2.1,
            color=color,
            label=f"{model_name} (AP = {ap_val:.4f})",
        )

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random Baseline (AUC = 0.5000)")
    ax_roc.set_title("(a) Receiver Operating Characteristic (ROC) Curve", fontsize=11, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax_roc.set_ylabel("True Positive Rate (Recall)", fontsize=10)
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.02])
    ax_roc.grid(True, linestyle=":", alpha=0.5)
    ax_roc.legend(loc="lower right", fontsize=9, frameon=True)

    ax_pr.axhline(
        baseline_prevalence,
        linestyle="--",
        color="gray",
        lw=1.2,
        label=f"No-Skill Baseline (AP = {baseline_prevalence:.4f})",
    )
    ax_pr.set_title("(b) Precision-Recall (PR) Curve", fontsize=11, fontweight="bold")
    ax_pr.set_xlabel("Recall (Sensitivity)", fontsize=10)
    ax_pr.set_ylabel("Precision (Positive Predictive Value)", fontsize=10)
    ax_pr.set_xlim([0.0, 1.0])
    ax_pr.set_ylim([0.0, 1.02])
    ax_pr.grid(True, linestyle=":", alpha=0.5)
    ax_pr.legend(loc="lower left", fontsize=9, frameon=True)

    plt.tight_layout()
    if save_path:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"[Saved 300 DPI Figure] {out}")
    if show:
        plt.show()
    plt.close(fig)
