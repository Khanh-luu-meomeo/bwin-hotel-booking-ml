# Supplementary analyses (16 December 2026)

Five scripts that close the gaps found when the repository was compared with the course labs and the Track 2 brief. Each reads only committed files, writes to `supplementary/results/`, and uses seed 42. Run from the repository root:

```
python supplementary/s1_overfitting_check.py     # use scikit-learn 1.6.1 for an exact match with T08
python supplementary/s2_shallow_tree.py
python supplementary/s3_lead_time_linearity.py
python supplementary/s4_model_comparison_bootstrap.py
python supplementary/s5_pms_value_cost_sensitivity.py
```

| Script | Gap it closes | Main output | Result (test set n = 23,785 unless stated) |
| --- | --- | --- | --- |
| s1 | Course module "Model Evaluation & Overfitting": train vs CV vs test was not reported | `s1_overfitting_check.csv` | ROC-AUC train / CV / test: LR 0.840 / 0.831 / 0.826; DT 0.862 / 0.838 / 0.831; RF 0.897 / 0.853 / 0.853. Refit models reproduce the committed test predictions exactly |
| s2 | Course decision tree lab: the Table 3 tree (depth 12, 288 leaves) cannot be read | `fig_s2_shallow_tree_300dpi.png`, `s2_shallow_tree_rules.txt` | Depth-3 illustrative tree on training data; first split deposit_type = Non Refund, then lead_time (11.5 and 7.5 days) and previous_cancellations. Test ROC-AUC 0.738. Not a model for Table 3 |
| s3 | Logistic regression assumption: lead_time linear in the log-odds was not tested | `s3_lead_time_linearity.csv`, `fig_s3_lead_time_linearity_300dpi.png` | Linearity rejected (likelihood-ratio chi2 = 452.7, df = 2, p < 0.001; AIC 90,482 vs 90,033). LR with a spline for lead_time: grouped 5-fold CV ROC-AUC 0.832 to 0.838 on training data; test 0.826 to 0.833 |
| s4 | Differences between models were reported without uncertainty | `s4_model_comparison_bootstrap.csv` | Paired bootstrap, 2,000 resamples. RF minus LR: ROC-AUC +0.027 [0.024, 0.030]. DT minus LR: ROC-AUC +0.004 [0.001, 0.008] but PR-AUC -0.012 [-0.015, -0.008]. Same direction on one row per repeated profile |
| s5 | The PMS "net gain" uses a value of 100 per catch and a cost of 15 per flag with no source | `s5_pms_value_cost_sensitivity.csv` | The best threshold moves from about 0.45 (ratio 2) to 0.05 to 0.11 (ratio 20); at the assumed ratio 6.67 it is 0.15 for LR. Descriptive only: thresholds here are read off the test set |

Notes for the team:

- s2 and s3 are checks and illustrations. The models in Table 3 are unchanged.
- s3 shows a CV-supported improvement for LR. Adopting it would mean re-running the LR notebook, Table 3 (T08) and T09 with the spline version; that is a team decision before the Results section is written.
- The fitted curves in the s3 figure hold the other terms at their most common value and are shifted to the observed mean, so the figure shows shape, not exact levels.
- The interpretation of every number here is the team's own work (course rule on generative AI).
