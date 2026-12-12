BWIN | MEMBER 2 | T-10: 300 DPI EDA FIGURES
=======================================================
Dataset: Hotel Booking Demand (n=119,390)
Source fields: X_train_raw + X_test_raw, aligned with their y labels
Target: is_canceled (1=canceled, 0=not canceled)
Visualization: count-weighted descriptive cancellation rates;
plot values are observed correlations, not causal or predictive effects.
Caution: Undefined market_segment has n=2; do not generalize that rate.
Note: Charts use 4 original included columns + labels, reconstructed
from complete train/test rows if original dataset is not present.

Deliverables (300 DPI PNG):
 - 01_cancellation_by_hotel_300dpi.png
 - 02_cancellation_by_deposit_300dpi.png
 - 03_cancellation_by_lead_time_300dpi.png
 - 04_cancellation_by_market_segment_300dpi.png

Group-aware split and target handling are documented separately in
member2_preprocessing_results/PREPROCESSING_REPORT.txt.
This code never edits either the original CSV or train/test artifacts.
