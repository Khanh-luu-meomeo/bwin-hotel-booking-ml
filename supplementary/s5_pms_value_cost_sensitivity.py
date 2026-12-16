"""Sensitivity of the PMS 'net gain' to its two assumptions.

T05's simulate_decision_thresholds (used in T09's column Est_Net_Gain_per_1000_Bookings) assumes a
value of 100 for each cancellation caught and a cost of 15 for each booking flagged. Neither number
has a source. Only their ratio matters for which threshold is best, so this script repeats the
calculation for value-to-cost ratios from 2 to 20 and reports the best threshold for each model.

The thresholds here are read off the test set, so this table only describes how strongly the answer
depends on the assumed ratio. It must not be used to pick a deployment threshold; thresholds for that
are chosen on out-of-fold training predictions (see the LR notebook and T08).
"""
import numpy as np
import pandas as pd

from _common import OUT, load_predictions, load_raw

_, Xte, _, y = load_raw()
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
rows = []
for key, name in [("lr", "Logistic Regression"), ("dt", "Decision Tree"), ("rf", "Random Forest")]:
    p, _ = load_predictions(key)
    flagged = np.array([(p >= t).sum() for t in thresholds])
    tp = np.array([((p >= t) & (y == 1)).sum() for t in thresholds])
    for ratio in (2, 3, 4, 6.67, 10, 20):
        gain = (tp * ratio - flagged) / len(y) * 1000  # in units of the flag cost, per 1,000 bookings
        i = int(np.argmax(gain))
        rows.append({"Model": name, "Value_per_catch_over_cost_per_flag": ratio, "Best_threshold": thresholds[i],
                     "Net_gain_per_1000_in_flag_cost_units": round(gain[i], 1),
                     "Flagged_%": round(100 * flagged[i] / len(y), 2),
                     "Recall_%": round(100 * tp[i] / (y == 1).sum(), 2),
                     "Precision_%": round(100 * tp[i] / max(flagged[i], 1), 2)})
out = pd.DataFrame(rows)
out.to_csv(OUT / "s5_pms_value_cost_sensitivity.csv", index=False)
print("T05 default 100/15 corresponds to ratio 6.67.")
print(out.to_string(index=False))
