"""
BWIN Final Assignment | Member 2 | Step 2: Booking-time preprocessing
====================================================================
Research decision: intended prediction at booking creation using retrospective PMS records.
Booking-time feature availability is not fully verified.
SAFETY / RESEARCH RULES
- Reads hotel_bookings.csv; NEVER overwrites it.
- Uses 23 selected PMS attributes; booking-time availability is not fully verified.
- Retains deposit_type in the baseline, with a no-deposit_type sensitivity check.
- Excludes final outcome fields and selected post-booking variables.
- Splits identical feature profiles into the SAME train/test partition to avoid
  obvious overlap. This approximates 80/20 and target stratification; it is NOT
  exactly the ordinary train_test_split(..., stratify=y) procedure.
- Fits imputers, encoders and scalers on TRAIN ONLY.
- Requires review by the group before calling preprocessing decisions final.

TO RUN (VS Code / Mac terminal):
    python3 -m pip install pandas numpy scipy scikit-learn joblib
    python3 BWIN_MEM2_02_Preprocessing.py

Keep this script in the same folder as hotel_bookings.csv.
Outputs go to member2_preprocessing_results/ beside the dataset.
"""

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_FILE = "hotel_bookings.csv"
OUTPUT_FOLDER = "member2_preprocessing_results"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CANDIDATE_SPLITS = 15

# Team decision (December 2026): keep these rows; they are flagged, not removed.
# Keeping suspicious rows avoids silently deleting real bookings.
DROP_ZERO_GUEST_ROWS = False
DROP_NEGATIVE_ADR_ROWS = False

# Retrospective PMS feature allowlist, not a verified booking-creation snapshot.
# deposit_type remains included despite uncertain booking-time availability.
# All other source columns not listed here are ignored.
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
    "total_nights",   # engineered from intended length of stay
    "total_guests",   # engineered from intended guests
]
CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "agent",  # booking agent ID is a category, NOT a continuous magnitude
    "customer_type",
]

# Additional fields intentionally held out until data availability is verified.
# 'adr' (average daily rate) may reflect later price changes in a final record.
EXCLUDED_REASONS = {
    "reservation_status": "final outcome; direct target leakage",
    "reservation_status_date": "final outcome timestamp; direct leakage",
    "assigned_room_type": "may only be assigned after booking",
    "booking_changes": "number of changes may include events after booking",
    "days_in_waiting_list": "may reflect post-booking process",
    "total_of_special_requests": "may include updated requests after booking",
    "country": "availability at booking creation must be verified",
    "company": "94% missing in initial EDA; excluded from baseline",
    "adr": "may represent updated / final rate; verify booking-time availability",
    "required_car_parking_spaces": "may be updated later; verify booking-time availability",
}


def locate_csv():
    script_folder = Path(__file__).resolve().parent
    for path in (script_folder / DATA_FILE, Path.cwd() / DATA_FILE):
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Can't find {DATA_FILE}. Put it next to this .py file (BWIN PROJECT)."
    )


def make_one_hot_encoder():
    # Works across older and newer scikit-learn releases.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def prepare_features(raw):
    df = raw.copy()
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["is_canceled"])
    # New features will be computed below, not required in original CSV.
    required.difference_update({"total_nights", "total_guests"})
    missing_cols = sorted(required.difference(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    df["is_canceled"] = pd.to_numeric(df["is_canceled"], errors="coerce")
    if df["is_canceled"].isna().any() or not df["is_canceled"].isin([0, 1]).all():
        raise ValueError("is_canceled must have only non-missing 0/1 labels.")

    for col in set(NUMERIC_FEATURES) - {"total_nights", "total_guests"}:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["adr", "adults", "children", "babies"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    zero_guest = (
        df[["adults", "children", "babies"]].notna().all(axis=1)
        & df[["adults", "children", "babies"]].sum(axis=1).eq(0)
    )
    negative_adr = (
        pd.to_numeric(df["adr"], errors="coerce").lt(0)
        if "adr" in df.columns else pd.Series(False, index=df.index)
    )
    flags = {
        "zero_guest_before_cleaning": int(zero_guest.sum()),
        "negative_adr_before_cleaning": int(negative_adr.sum()),
        "exact_duplicate_extra_in_original_csv": int(raw.duplicated().sum()),
    }

    excluded_row_mask = pd.Series(False, index=df.index)
    if DROP_ZERO_GUEST_ROWS:
        excluded_row_mask |= zero_guest
    if DROP_NEGATIVE_ADR_ROWS:
        excluded_row_mask |= negative_adr
    df = df.loc[~excluded_row_mask].copy()
    flags["excluded_rows_by_optional_rules"] = int(excluded_row_mask.sum())

    # Do not fill children with 0 unconditionally; use TRAIN-fitted median.
    # min_count retains NA if any intended guest count is missing.
    df["total_nights"] = (
        df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    )
    df["total_guests"] = df[["adults", "children", "babies"]].sum(
        axis=1, min_count=3
    )

    # Treat agent ID as a category; sentinel indicates MISSING, not necessarily
    # proof there was no travel agent. Nothing is guessed about missing IDs.
    agent_numeric = pd.to_numeric(df["agent"], errors="coerce")
    df["agent"] = agent_numeric.map(
        lambda v: f"AGENT_{int(v)}" if pd.notna(v) else "__MISSING_AGENT__"
    )

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("object")
    y = df["is_canceled"].astype("int64")
    return df, X, y, flags


def grouped_near_stratified_split(X, y):
    # A feature profile identical across two rows must not cross train/test.
    # This conservatively also groups *different* bookings that share exactly
    # the same included features. A unique booking ID is unavailable.
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    cv = GroupShuffleSplit(
        n_splits=CANDIDATE_SPLITS,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    overall_rate = float(y.mean())
    best = None
    best_score = float("inf")
    for train_idx, test_idx in cv.split(X, y, groups):
        test_fraction = len(test_idx) / len(X)
        test_rate = float(y.iloc[test_idx].mean())
        train_rate = float(y.iloc[train_idx].mean())
        score = (
            3 * abs(test_fraction - TEST_SIZE)
            + abs(test_rate - overall_rate)
            + abs(train_rate - overall_rate)
        )
        if score < best_score:
            best_score = score
            best = (train_idx, test_idx)

    train_idx, test_idx = best
    overlap = np.intersect1d(groups[train_idx], groups[test_idx])
    if len(overlap):
        raise RuntimeError("Group overlap detected: aborting before saving files.")
    return train_idx, test_idx, groups


def build_preprocessor():
    numerical = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        ("onehot", make_one_hot_encoder()),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numerical, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def main():
    source = locate_csv()
    out_dir = source.parent / OUTPUT_FOLDER
    out_dir.mkdir(exist_ok=True, parents=True)
    raw = pd.read_csv(source)
    df, X, y, flags = prepare_features(raw)

    train_idx, test_idx, groups = grouped_near_stratified_split(X, y)
    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)

    preprocessor = build_preprocessor()
    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)
    X_train_encoded = sparse.csr_matrix(X_train_encoded)
    X_test_encoded = sparse.csr_matrix(X_test_encoded)

    if X_train_encoded.shape[1] != X_test_encoded.shape[1]:
        raise RuntimeError("Feature columns differ between train and test!")
    if not np.isfinite(X_train_encoded.data).all() or not np.isfinite(X_test_encoded.data).all():
        raise RuntimeError("Encoded features contain NaN/Inf; check source data.")

    # Reproducible artifacts for both Logistic Regression and Random Forest.
    sparse.save_npz(out_dir / "X_train.npz", X_train_encoded)
    sparse.save_npz(out_dir / "X_test.npz", X_test_encoded)
    y_train.rename("is_canceled").to_csv(out_dir / "y_train.csv", index=False)
    y_test.rename("is_canceled").to_csv(out_dir / "y_test.csv", index=False)
    X_train.to_csv(out_dir / "X_train_raw.csv", index=False)
    X_test.to_csv(out_dir / "X_test_raw.csv", index=False)
    joblib.dump(preprocessor, out_dir / "preprocessor.joblib")

    feature_names = preprocessor.get_feature_names_out()
    pd.DataFrame({"feature_name": feature_names}).to_csv(
        out_dir / "feature_names.csv", index=False
    )
    split_ids = pd.DataFrame({
        "original_row_index_zero_based": np.r_[df.index.to_numpy()[train_idx], df.index.to_numpy()[test_idx]],
        "split": ["train"] * len(train_idx) + ["test"] * len(test_idx),
    })
    split_ids.to_csv(out_dir / "split_row_ids.csv", index=False)
  
    feature_policy = [
        {
            "source_feature": c,
            "decision": "INCLUDE",
            "reason": (
                "Retained in baseline; booking-time availability uncertain; sensitivity tested"
                if c == "deposit_type"
                else "Retained PMS attribute; booking-time availability not fully verified"
            ),
        }
        for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ] + [
        {"source_feature": c, "decision": "EXCLUDE", "reason": reason}
        for c, reason in EXCLUDED_REASONS.items() if c in raw.columns
    ]

    pd.DataFrame(feature_policy).to_csv(out_dir / "feature_policy.csv", index=False)


    summary = {
        "prediction_timing": "AT_BOOKING_CREATION",
        "prediction_timing_note": (
            "The intended prediction point is booking creation. "
            "The dataset contains retrospective PMS records, so "
            "booking-time availability cannot be verified for every feature. "
            "deposit_type is retained in the baseline, with a separate "
            "no-deposit_type sensitivity analysis."
        ),

        "source_csv": str(source),
        "rows_original": len(raw),
        "rows_after_optional_exclusion": len(df),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "actual_test_fraction": round(len(test_idx) / len(df), 6),
        "overall_cancel_rate": round(float(y.mean()), 6),
        "train_cancel_rate": round(float(y_train.mean()), 6),
        "test_cancel_rate": round(float(y_test.mean()), 6),
        "total_included_input_features": len(NUMERIC_FEATURES + CATEGORICAL_FEATURES),
        "encoded_features": X_train_encoded.shape[1],
        "identical_feature_groups": int(len(np.unique(groups))),
        "overlapping_feature_groups_train_test": 0,
        "drop_zero_guest_rows": DROP_ZERO_GUEST_ROWS,
        "drop_negative_adr_rows": DROP_NEGATIVE_ADR_ROWS,
        "train_fit_only": True,
        "random_state": RANDOM_STATE,
        "group_split_candidates": CANDIDATE_SPLITS,
        **flags,
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "BWIN | MEMBER 2 | PREPROCESSING REPORT",
        "=" * 66,
        f"Original rows: {len(raw):,}",
        f"Rows processed: {len(df):,}",
        f"Train rows: {len(train_idx):,} | Test rows: {len(test_idx):,}",
        f"Actual train/test ratio: {1-len(test_idx)/len(df):.2%} / {len(test_idx)/len(df):.2%}",
        f"Cancellation rate (all/train/test): {y.mean():.2%} / {y_train.mean():.2%} / {y_test.mean():.2%}",
        f"Input features: {X.shape[1]} | Encoded features: {X_train_encoded.shape[1]}",
        f"Duplicate original rows beyond first: {flags['exact_duplicate_extra_in_original_csv']:,}",
        f"Zero-guest rows BEFORE cleaning: {flags['zero_guest_before_cleaning']:,}",
        f"Negative ADR rows BEFORE cleaning: {flags['negative_adr_before_cleaning']:,}",
        "",
        "GROUP POLICY / CAUTION",
        "- No duplicate rows are automatically deleted.",
        "- Identical INCLUDED input-feature profiles are kept in one partition.",
        "- 80/20 and class proportions are APPROXIMATE, not exact stratify=y.",
        "- No booking IDs exist; grouping may combine distinct bookings.",
        "- This is not a temporal split and does not establish prospective performance.",
        "",
        "FEATURE AVAILABILITY / CAUTION",      
        "- The 23 inputs are selected from retrospective PMS records.",
        "- deposit_type is retained in the baseline model.",
        "- Its booking-time availability is uncertain; sensitivity is reported.",
        "- Final status, room assignment, later booking changes and derived",
        "  is_room_changed are NOT used to train the models.",
        "- Country, ADR, special requests and parking spaces are held out",
        "  until their availability at booking creation is justified.",
        "- This dataset is a final record, not a full dated history of each",
        "  booking. Booking-time availability cannot be proven for every field.",
        "- total_nights & total_guests are engineered. Their components are",
        "  also kept; LR coefficients may be affected by linear dependencies.",
        "",
        "MISSING DATA",
        "- Numeric: impute median based ONLY on training data; scale on TRAIN.",
        "- Categoricals: add __MISSING__ category; one-hot fit on TRAIN.",
        "- Agent NA mapped to __MISSING_AGENT__; the data article defines a NULL",
        "  agent as a booking made without a travel agent.",
        "",
        "DECISIONS USED FOR ALL MODELS IN THIS REPOSITORY (December 2026)",
        "- 180 zero-guest rows and 1 negative-ADR row: retained (flagged, not removed).",
        "- Duplicates kept; group-aware holdout used by LR, DT and RF.",
        "- The 23 input features above are used by every model.",
        "- Sensitivity checks added in the model notebooks and checks/: temporal",
        "  (train to 2016, test 2017), without deposit_type, by hotel, one row per",
        "  repeated test profile.",
        "",
        "OUTPUTS",
        "- X_train.npz / X_test.npz: sparse encoded features",
        "- y_train.csv / y_test.csv: cancellation labels",
        "- X_train_raw.csv / X_test_raw.csv: unencoded modeling inputs",
        "- preprocessor.joblib: TRAIN-fitted sklearn preprocessor",
        "- feature_names.csv / feature_policy.csv / split_row_ids.csv",
        "- run_summary.json: numeric verification info",
    ]
    (out_dir / "PREPROCESSING_REPORT.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines[:11]))
    print(f"\nDONE. Saved preprocessing artifacts in: {out_dir.resolve()}")
    print("Original hotel_bookings.csv was NOT modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"\nERROR: {err}", file=sys.stderr)
        raise
