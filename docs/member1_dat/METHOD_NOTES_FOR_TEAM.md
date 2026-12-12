# Method notes for the team (from Member 1's checks)

These points came up while running the Logistic Regression on Member 2's data. Each one needs a team decision or a change in the paper. The brief weights pipeline correctness at 25% and evaluation at 20% of the paper mark, so they matter.

| # | Issue | Evidence | Proposed action | Owner |
| --- | --- | --- | --- | --- |
| 1 | `deposit_type` may record events after booking | Non Refund bookings are cancelled 99.8% (city) and 96.7% (resort) in training data, against 30% and 25% for No Deposit. The data paper says deposit type reflects payments before arrival or cancellation. A 2026 preprint reports the same pattern | Keep the main model, but report results without deposit_type (LR ROC-AUC 0.805, a drop of 0.021) and do the same check for RF and XGBoost. Do not read the Non Refund odds ratio (363) as an effect | All |
| 2 | Odds ratios depend on whether deposit_type is in the model | Without it, Groups (versus Direct) goes from 1.78 to 10.72; Offline TA/TO from 0.94 to 2.46; total_nights loses significance. 63% of Non Refund bookings are Groups | Table 4 shows both columns (`member1_lr_results/table4_odds_ratios_with_without_deposit.csv`); interpret the pattern, not single coefficients | Dat |
| 3 | "AT_BOOKING_CREATION" overstates what the data allow | Values are snapshots as of the day before arrival (Antonio et al., 2019a) | Describe features as "recorded in the PMS, excluding variables generated after booking"; state the limitation | Chau (Section 3) |
| 4 | Random split overstates future performance | LR ROC-AUC 0.826 on the random split, 0.797 when training on 2015 to 2016 and testing on 2017 | Keep the shared split for Table 3; report the temporal result as a robustness check for every model | Dat, Khanh |
| 5 | Threshold choice affects the model comparison | LR without class weights has recall 0.48 at 0.5 and 0.72 at 0.358; T-05 fixes 0.5 inside CV and labels any given y_pred as 0.5 | Choose each model's threshold on training out-of-fold predictions, or compare at one stated rule; always add ROC-AUC and PR-AUC (see `REVIEW_OF_M3_T05.md`) | Khanh |
| 6 | The brief requires precision, recall and F1 per class | `T05_evaluation_framework.py` reports class 1 only | Report both classes in Table 3 (`member1_lr_results/lr_per_class_report.csv` has the LR rows) | Khanh |
| 7 | Table 2 (preprocessing steps in order) has no owner | Required by the brief for Track 2 | Add to T-11 | Chau |
| 8 | `preprocessor.joblib` does not load in scikit-learn 1.9 | Loading fails with an internal class error | Agree one scikit-learn version for the team and state it in the paper; the LR notebook rebuilds the preprocessor in code where needed | Chau |
| 9 | `arrival_date_year` is a numeric feature | 2017 has only 8 months and is never seen when training on earlier years | Consider dropping it from the shared feature list, or state it | Chau |
| 10 | Agent ID has 325 levels, 214 with fewer than 50 bookings | Grouping rare agents changes LR ROC-AUC by 0.0003 | Use `min_frequency=50` in the encoder for readable coefficients | Chau |
| 11 | Tracker T-06 describes a different split | Tracker says stratified 80/20 and an `is_room_changed` feature; the code uses a grouped split and leaves `is_room_changed` out because it leaks | Update the tracker text so the paper describes what the code does | Chau |
| 12 | Missing agent means "no agent" | The data paper defines NULL agent as not applicable | Call the category "no agent" in the paper | Chau |
| 13 | XGBoost is outside the Track 2 method list | The brief scopes classification to "a decision tree, random forest or logistic regression" | Either replace XGBoost with a decision tree, or keep it only as an extra model and ask the lecturer from the contact address before 20 December | All, Chau sends the email |

## Deadlines from the brief

- Register the team: Sunday 13 December 2026, 23:59. Team 33's working title is still empty on the class sheet.
- Confirm track and topic: Sunday 20 December 2026, 23:59.
- Submit paper and video: Sunday 18 January 2027, 23:59.
