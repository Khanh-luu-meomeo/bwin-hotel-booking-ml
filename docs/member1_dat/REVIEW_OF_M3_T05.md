# Member 1 review of `T05_evaluation_framework.py` (Member 3, commit 5c5a389)

Reviewed by Dat on 12/12/2026. I ran the file locally against Chau's split and my `outputs/predictions/lr_predictions.csv`.

Status on 16/12/2026: points 1 to 4 are handled in T08 (exact LR threshold, per-class metrics in Table 3, each model's threshold chosen on out-of-fold training predictions, XGBoost replaced by a decision tree). Point 5 is covered by `supplementary/s5_pms_value_cost_sensitivity.py`. Point 6 by `supplementary/s1` and the reliability results in Table 3 (ECE). Point 7 is stated in the root README. T05 itself is unchanged because T08 and T09 call it directly.

## What works

- `verify_predictions_alignment` accepts the LR file: 23,785 rows, `test_row_id` 0..n-1, `y_true` equal to `y_test`.
- The CV design matches mine: StratifiedGroupKFold, 5 folds, groups are identical raw feature profiles, preprocessing refit inside each fold, seed 42. LR (C=0.1, L2) through `evaluate_cv_on_train` gives ROC-AUC 0.8308 +/- 0.0070. My notebook, which also refits preprocessing inside each fold, reports 0.8308 +/- 0.0063. Same number, so the two pipelines agree.
- Column lists in T05 match the 23 columns in `X_train_raw.csv` exactly.
- Segment results for LR through T05: City ROC-AUC 0.831, F1 0.713; Resort ROC-AUC 0.799, F1 0.596. Same as my notebook.

## Issues to fix before the results section

1. **Threshold label is wrong when `y_pred` is passed.** `evaluate_test_predictions` writes `Threshold = 0.50` by default even when the given `y_pred` came from another threshold. For LR the row says 0.50 but the predictions use 0.358. Fix: always pass `threshold=`, or set the column to `"given"` when `y_pred` is supplied. It also rounds to 2 decimals (0.358 becomes 0.36).
2. **No per-class metrics.** The brief asks for precision, recall and F1 per class. T05 reports class 1 only (plus specificity, which is recall of class 0). Add precision/recall/F1 for class 0 and macro F1. My notebook cell 18 shows the extra columns.
3. **CV metrics are at 0.50, test metrics may not be.** `evaluate_cv_on_train` fixes 0.50 inside the folds. If test results use a tuned threshold, the CV F1 (0.627 for LR) and test F1 (0.686) are not comparable. Either report only threshold-free metrics in CV (ROC-AUC, PR-AUC, Brier), or add a `threshold` argument.
4. **Same threshold rule for every model.** For a fair Table 3, RF and XGBoost should pick their threshold the same way as LR: maximise F1 on out-of-fold training predictions, never on the test set. Otherwise also report all models at 0.50 side by side.
5. **Decision simulator assumptions.** `simulate_decision_thresholds` uses 100 recovered revenue per caught cancellation and 15 per flag. These numbers have no source, and the gain rises as the threshold falls because a false alarm costs only 15. State them as assumptions in the paper, or replace them with the cost ratios we agree on (my notebook uses C_FP:C_FN from 1:3 to 5:1).
6. **Calibration.** Brier is there. If we keep the calibration plot, add ECE or a reliability curve so the claim about calibration has a number (LR: ECE 0.020).
7. Minor: the module downloads from `raw.githubusercontent.com` when no local folder is found. That is fine for Colab, but the paper should say results were produced from the committed split files.

## Interface I follow

- File: `outputs/predictions/lr_predictions.csv`, columns `test_row_id, y_true, y_pred, y_prob`, `y_pred` at t_F1 = 0.358 chosen on OOF training predictions.
- Comparison row with per-class metrics: `member1_lr_results/lr_T05_comparison_row.csv`.
