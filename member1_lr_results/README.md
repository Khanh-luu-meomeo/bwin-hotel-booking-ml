# member1_lr_results

Outputs of `notebooks/02_(DAT)_logistic_regression.ipynb` (Member 1, Dat). Regenerated on every run.

| File | Content | Use in the paper |
| --- | --- | --- |
| `lr_test_metrics.csv` | Dummy and LR at thresholds 0.50, 0.358 (F1-optimal) and 0.61 (cost 2:1) | Table 3 (LR rows) |
| `lr_per_class_report.csv` | Precision, recall, F1 per class at 0.50 and 0.358 | Table 3, per-class columns |
| `lr_bootstrap_ci.csv` | 95% bootstrap intervals; paired difference without deposit_type | Results text |
| `cv_grid_results.csv` | All 16 grid configurations with CV ROC-AUC, PR-AUC, F1 | Method (hyperparameter choice) |
| `lr_run_info.json` | Chosen hyperparameters, thresholds, library versions | Method |
| `threshold_cost_sensitivity.csv` | Cost-optimal threshold for six cost ratios | RQ3 |
| `lr_temporal_sensitivity.csv` | Train 2015 to 2016, test 2017 | Robustness |
| `lr_feature_sensitivity.csv` | Without deposit_type; rare agents grouped | Robustness |
| `lr_by_hotel.csv` | City versus Resort | RQ2 |
| `lr_calibration.csv` | Brier score and ECE, chosen model versus class-weighted model | Method (model selection) |
| `statsmodels_odds_ratios_ci.csv` | Odds ratios with 95% CI, agent-clustered errors | Table 4 |
| `table4_odds_ratios_with_without_deposit.csv` | Same model with and without deposit_type; each model has its own OR, 95% CI and p-value columns | Table 4 |
| `lr_coefficients_odds_ratios.csv` | All regularised coefficients of the prediction model. The coefficients of total_nights, total_guests and their components are not identified separately; read them only through `supplementary/results/s9_total_component_effects.csv` | Appendix |
| `lr_T05_comparison_row.csv` | LR row in Member 3's T-05 format plus per-class metrics | Table 3 |
| `lr_test_predictions.csv` | Original row index, y_true, probability, predictions at 0.50 and 0.358 | Hand-over |
| `lr_final_model.joblib` | Fitted model (scikit-learn 1.9.1) | Reuse |
| `fig_lr_roc.png`, `fig_lr_pr.png`, `fig_lr_confusion.png`, `fig_lr_calibration.png` | 300 DPI figures | Figures |

The shared prediction file for Member 3 is `outputs/predictions/lr_predictions.csv` (y_pred at threshold 0.358).
