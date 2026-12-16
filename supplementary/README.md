# Supplementary analyses (16 December 2026)

Nine scripts that close the gaps found when the repository was compared with the course labs and the Track 2 brief. Each reads only committed files, writes to `supplementary/results/`, and uses seed 42. Run from the repository root:

```
python supplementary/s1_overfitting_check.py     # use scikit-learn 1.6.1 for an exact match with T08
python supplementary/s2_shallow_tree.py
python supplementary/s3_lead_time_linearity.py
python supplementary/s4_model_comparison_bootstrap.py
python supplementary/s5_pms_value_cost_sensitivity.py
python supplementary/s6_complexity_curves.py      # about 15 minutes on 2 cores
python supplementary/s7_gradient_descent_lr.py    # about 3 minutes
python supplementary/s8_anomaly_duplicate_sensitivity.py path/to/hotel_bookings.csv   # about 10 minutes; needs the original CSV
python supplementary/s9_total_component_coefficients.py
```

| Script | Gap it closes | Main output | Result (test set n = 23,785 unless stated) |
| --- | --- | --- | --- |
| s1 | Course module "Model Evaluation & Overfitting": train vs CV vs test was not reported | `s1_overfitting_check.csv` | ROC-AUC train / CV / test: LR 0.840 / 0.831 / 0.826; DT 0.862 / 0.838 / 0.831; RF 0.897 / 0.853 / 0.853. Refit models reproduce the committed test predictions exactly |
| s2 | Course decision tree lab: the Table 3 tree (depth 12, 288 leaves) cannot be read | `fig_s2_shallow_tree_300dpi.png`, `s2_shallow_tree_rules.txt` | Depth-3 illustrative tree on training data; first split deposit_type = Non Refund, then lead_time (11.5 and 7.5 days) and previous_cancellations. Test ROC-AUC 0.738. Not a model for Table 3 |
| s3 | Logistic regression assumption: lead_time linear in the log-odds was not tested | `s3_lead_time_linearity.csv`, `fig_s3_lead_time_linearity_300dpi.png` | Linearity rejected (likelihood-ratio chi2 = 452.7, df = 2, p < 0.001; AIC 90,482 vs 90,033). LR with a spline for lead_time: grouped 5-fold CV ROC-AUC 0.832 to 0.838 on training data; test 0.826 to 0.833 |
| s4 | Differences between models were reported without uncertainty | `s4_model_comparison_bootstrap.csv` | Paired bootstrap, 2,000 resamples. RF minus LR: ROC-AUC +0.027 [0.024, 0.030]. DT minus LR: ROC-AUC +0.004 [0.001, 0.008] but PR-AUC -0.012 [-0.015, -0.008]. Same direction on one row per repeated profile |
| s5 | The PMS "net gain" uses a value of 100 per catch and a cost of 15 per flag with no source | `s5_pms_value_cost_sensitivity.csv` | The best threshold moves from about 0.45 (ratio 2) to 0.05 to 0.11 (ratio 20); at the assumed ratio 6.67 it is 0.15 for LR. Descriptive only: thresholds here are read off the test set |
| s6 | Course module "Model Evaluation & Overfitting": the classic train vs validation curve over model complexity was not shown | `s6_complexity_curves.csv`, `fig_s6_complexity_curves_300dpi.png` | Grouped 5-fold CV on training data. DT with min_samples_leaf = 1: validation ROC-AUC peaks at depth 12 (0.837) and falls to 0.731 for a fully grown tree, while train rises to 0.999. With min_samples_leaf = 25 the fall is small (0.841 at depth 12, 0.842 at depth 14, 0.829 fully grown; fold SD about 0.007). LR: validation peaks at C = 0.1 (0.832); C = 0.0001 underfits (0.779) |
| s7 | Course LR lab fits logistic regression by gradient descent; the repository only used library solvers | `s7_gradient_descent_lr.csv`, `s7_gradient_descent_history.csv`, `fig_s7_gradient_descent_300dpi.png` | Batch gradient descent (learning rate 1.0, 40,000 steps) on the same L2-penalised log loss as C = 0.1 reaches objective 0.453198 vs 0.453197 for lbfgs; test ROC-AUC 0.8263 vs 0.8263 for the committed liblinear model; test probabilities differ by at most 0.007 |
| s8 | Team decision to keep repeated rows and the 181 anomalous rows (180 zero-guest, 1 negative ADR) had no sensitivity check | `s8_anomaly_duplicate_sensitivity.csv` | Same hyperparameters and thresholds, only the training rows change. Without the 181 rows: ROC-AUC changes by at most 0.0003. Without repeated rows in training: -0.010 (LR), -0.005 (DT), -0.010 (RF) on the full test set and at most 0.002 on the test set without repeated rows. Model ranking unchanged. Baseline refits reproduce the committed test ROC-AUC |
| s9 | LR keeps total_nights, total_guests and their components, so their separate coefficients are not identified | `s9_total_component_checks.csv`, `s9_total_component_effects.csv` | total_nights equals weekend + week nights in 100% of training rows; total_guests equals adults + children + babies in 99.997%. The total_guests coefficient alone is negative, yet one more adult raises the odds (combined OR 1.097 per adult). One more weekday night: OR 1.066; weekend night: 1.048 (statsmodels, total_nights alone: 1.050 [1.029, 1.072]) |

Notes for the team:

- s2, s3, s6, s7, s8 and s9 are checks and illustrations. The models in Table 3 are unchanged.
- s3 shows a CV-supported improvement for LR. Adopting it would mean re-running the LR notebook, Table 3 (T08) and T09 with the spline version; that is a team decision before the Results section is written.
- The fitted curves in the s3 figure hold the other terms at their most common value and are shifted to the observed mean, so the figure shows shape, not exact levels.
- The interpretation of every number here is the team's own work (course rule on generative AI).
- s6 uses its own grouped CV split, so its depth-12 value (0.841) differs slightly from T08's grid (0.838). Depth 14 is 0.0006 higher than depth 12, far inside one fold SD, so the s6 curve supports T08's choice rather than overturning it.
- s7 is the bridge from the lab to the library: liblinear and lbfgs minimise the same penalised log loss that the lab minimises by gradient descent, they just converge in fewer steps. liblinear also penalises the intercept slightly, which explains the 0.007 probability gap.
- s8 supports the team decisions on repeated and anomalous rows: neither changes the conclusions. The original `hotel_bookings.csv` is not in the repository (Member 2 reads it locally); s8 checks that its row order matches `split_row_ids.csv` before running.
- s9: interpret the total and component variables only through the combined effects in s9 or through the statsmodels model in Table 4, not through the separate scikit-learn coefficients.
