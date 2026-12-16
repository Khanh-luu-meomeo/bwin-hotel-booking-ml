"""Shared loaders for the supplementary analyses. Run every script from the repository root."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
M2 = ROOT / "member2_preprocessing_results"
OUT = ROOT / "supplementary" / "results"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
CAT = ["hotel", "arrival_date_month", "meal", "market_segment", "distribution_channel",
       "reserved_room_type", "deposit_type", "agent", "customer_type"]


def load_raw():
    Xtr = pd.read_csv(M2 / "X_train_raw.csv", low_memory=False)
    Xte = pd.read_csv(M2 / "X_test_raw.csv", low_memory=False)
    ytr = pd.read_csv(M2 / "y_train.csv")["is_canceled"].to_numpy()
    yte = pd.read_csv(M2 / "y_test.csv")["is_canceled"].to_numpy()
    return Xtr, Xte, ytr, yte


def load_encoded():
    return (sparse.load_npz(M2 / "X_train.npz").tocsr(), sparse.load_npz(M2 / "X_test.npz").tocsr())


def load_predictions(key):
    d = pd.read_csv(ROOT / "outputs" / "predictions" / f"{key}_predictions.csv")
    return d["y_prob"].to_numpy(), d["y_pred"].to_numpy()


def run_info():
    lr = json.loads((ROOT / "member1_lr_results" / "lr_run_info.json").read_text())
    t8 = json.loads((ROOT / "member3_rf_dt_results" / "t08_run_info.json").read_text())
    return lr, t8
