"""
BWIN Final Assignment | Member 2 | Step 1: EDA & Data-Quality Audit
Dataset: Hotel Booking Demand (City Hotel + Resort Hotel)

HOW TO RUN (Spyder / VS Code / Terminal):
  1) Save this file next to the original 'hotel_bookings.csv'.
  2) Install packages if needed: pip install pandas matplotlib
  3) Run this script. It never edits the original CSV.
  4) Read EDA_REPORT.txt and PNG charts in the 'member2_eda_results' folder.

IMPORTANT: This is a diagnostic audit, NOT a final preprocessing decision.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_FILENAME = "hotel_bookings.csv"
OUTPUT_DIRNAME = "member2_eda_results"


def get_file_path():
    try:
        script_dir = Path(__file__).resolve().parent
    except NameError:
        script_dir = Path.cwd()
    candidates = [script_dir / DATA_FILENAME, Path.cwd() / DATA_FILENAME]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Chưa tìm thấy hotel_bookings.csv. Hãy đặt file CSV cùng thư mục với "
        "BWIN_Member2_01_EDA_Audit.py, rồi chạy lại.\n"
        f"Đã tìm tại: {', '.join(str(p) for p in candidates)}"
    )


def percent(value):
    return f"{value:.2%}"


def main():
    source = get_file_path()
    out_dir = source.parent / OUTPUT_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(source)
    df = raw.copy()  # Never change original file
    lines = []

    def add(message=""):
        lines.append(str(message))
        print(message)

    add("BWIN | MEMBER 2 | INITIAL EDA & DATA QUALITY REPORT")
    add("=" * 67)
    add(f"Dataset path: {source}")
    add(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
    add(f"Column list: {', '.join(df.columns)}")

    add("\n[1] MISSING VALUES (khong tu dong fill/drop)")
    missing = df.isna().sum().sort_values(ascending=False)
    for name, count in missing[missing > 0].items():
        add(f"  {name:30s}: {count:>8,} ({count / len(df):6.2%})")
    if not (missing > 0).any():
        add("  No missing values detected by pandas.")
    add("  NOTE: Kiểm tra định nghĩa NULL theo paper gốc, đặc biệt agent/company.")

    if "is_canceled" not in df.columns:
        raise KeyError("Dataset must contain the 'is_canceled' target column.")
    df["is_canceled"] = pd.to_numeric(df["is_canceled"], errors="coerce")
    add("\n[2] TARGET: is_canceled")
    target_counts = df["is_canceled"].value_counts(dropna=False).sort_index()
    for cls, n in target_counts.items():
        add(f"  class {cls}: {n:,} rows ({n/len(df):.2%})")

    if "hotel" in df.columns:
        add("\n[3] HOTEL TYPE & CANCELLATION RATES")
        summary = df.groupby("hotel", dropna=False)["is_canceled"].agg(["count", "mean"])
        for name, row in summary.iterrows():
            add(f"  {name}: {int(row['count']):,} rows | cancellation: {row['mean']:.2%}")

    add("\n[4] DUPLICATE DIAGNOSTICS (TUYET DOI KHONG XOA TU DONG)")
    exact_duplicate_extra = int(raw.duplicated().sum())
    duplicate_any = raw.duplicated(keep=False)
    add(f"  Exact duplicate rows beyond first occurrence: {exact_duplicate_extra:,}")
    add(f"  Rows belonging to any duplicate group: {duplicate_any.sum():,}")
    add("  Duplicate status by target (for auditing):")
    for flag in [False, True]:
        mask = (duplicate_any == flag)
        n = int(mask.sum())
        if n:
            cancel_rate = df.loc[mask, "is_canceled"].mean()
            add(f"    duplicate_group={flag}: n={n:,}; cancel_rate={cancel_rate:.2%}")
    add("  WARNING: Khong co booking ID => khong the chung minh duplicates la loi,")
    add("  cung khong the khang dinh chung la nhieu phong cung mot doan khach.")
    add("  CAN QUYET DINH SAU: giu, loai, hoac phan tich sensitivity.")

    add("\n[5] INVALID / SUSPICIOUS VALUES")
    needed = ["adults", "children", "babies"]
    if all(k in df.columns for k in needed):
        guests = df[needed].apply(pd.to_numeric, errors="coerce")
        zero_guest = guests.notna().all(axis=1) & guests.sum(axis=1).eq(0)
        add(f"  Zero-guest rows (3 fields present): {int(zero_guest.sum()):,}")
        add(f"  Guest count unknown (at least 1 field missing): {int(guests.isna().any(axis=1).sum()):,}")
    if "adr" in df.columns:
        adr = pd.to_numeric(df["adr"], errors="coerce")
        add(f"  Negative ADR rows: {int(adr.lt(0).sum()):,}")
        add(f"  Zero ADR rows: {int(adr.eq(0).sum()):,}")
        add(f"  Highest ADR: {adr.max():.2f}")
    if all(k in df.columns for k in ["stays_in_weekend_nights", "stays_in_week_nights"]):
        nights = df[["stays_in_weekend_nights", "stays_in_week_nights"]].apply(
            pd.to_numeric, errors="coerce"
        )
        add(f"  Zero-night rows: {int(nights.sum(axis=1).eq(0).sum()):,}")

    add("\n[6] FEATURE AVAILABILITY / LEAKAGE AUDIT")
    for col, note in [
        ("reservation_status", "DROP: final outcome is known after the event"),
        ("reservation_status_date", "DROP: final outcome timestamp"),
        ("assigned_room_type", "REVIEW: may only be known after booking"),
        ("booking_changes", "REVIEW: captures later amendments up to check-in/cancellation"),
        ("days_in_waiting_list", "REVIEW: evaluate availability at prediction time"),
        ("total_of_special_requests", "REVIEW: could change over time"),
        ("country", "REVIEW: availability depends on booking workflow"),
    ]:
        if col in df.columns:
            add(f"  {col:29s}: {note}")
    add("  Proposed engineered variables: total_nights and total_guests.")
    add("  is_room_changed (reserved vs assigned) may leak FUTURE information;")
    add("  do not add until the group clearly defines the prediction time.")

    # Chart 1: Cancellation rates by hotel
    if "hotel" in df.columns:
        rates = df.groupby("hotel")["is_canceled"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(8, 4.8))
        (rates * 100).plot(kind="bar", ax=ax)
        ax.set_title("Cancellation rate by hotel type")
        ax.set_ylabel("Cancellation rate (%)")
        ax.set_xlabel("Hotel type")
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        fig.savefig(out_dir / "01_cancellation_by_hotel.png", dpi=180)
        plt.close(fig)

    # Chart 2: Missing values, non-zero columns only
    nonzero = missing[missing > 0].head(12)
    if len(nonzero):
        fig, ax = plt.subplots(figsize=(9, 4.8))
        (nonzero / len(df) * 100).sort_values().plot(kind="barh", ax=ax)
        ax.set_title("Missing values by variable")
        ax.set_xlabel("Missing (%)")
        fig.tight_layout()
        fig.savefig(out_dir / "02_missing_values.png", dpi=180)
        plt.close(fig)

    # Chart 3: Lead-time distribution, trimmed to 99th percentile for visibility
    if "lead_time" in df.columns:
        lead_time = pd.to_numeric(df["lead_time"], errors="coerce")
        cutoff = lead_time.quantile(0.99)
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for cls, label in [(0, "Not canceled"), (1, "Canceled")]:
            s = lead_time[df["is_canceled"].eq(cls)]
            ax.hist(s[s.le(cutoff)].dropna(), bins=35, alpha=0.6, label=label)
        ax.set_title("Lead time by cancellation status (up to p99)")
        ax.set_xlabel("Lead time (days)")
        ax.set_ylabel("Booking count")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "03_lead_time_by_cancellation.png", dpi=180)
        plt.close(fig)

    add("\n[7] NEXT: GROUP DECISIONS NEEDED BEFORE PREPROCESSING")
    add("  - Prediction time: at booking creation or shortly before arrival?")
    add("  - Which columns are available at that time?")
    add("  - Missing-value plan + anomaly/exclusion rules with justification.")
    add("  - Duplicate policy (do not automatically drop all).")
    add("  - Train/test split about 80/20 (random_state=42); the final split is group-aware, see PREPROCESSING_REPORT.txt")
    add("  - Fit imputers, encoders and scalers on TRAIN ONLY via sklearn Pipeline.")
    add("  - Share one common split and preprocessing plan with Member 1 and 3.")

    report_path = out_dir / "EDA_REPORT.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nDONE: Reports and charts saved to: {out_dir.resolve()}")
    print("This script only reads your CSV; the original data is unchanged.")


if __name__ == "__main__":
    main()
