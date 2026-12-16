# T-03 Research questions (final draft for team approval)

Owner: Dat (Member 1). Status: waiting for approval by Chau and Khanh.

The tracker asks for three questions on model performance, cancellation factors, and use in a property management system (PMS). The third is written as a measurable threshold question, because "PMS application" in general cannot be answered with the data.

| RQ | Question (for the paper) | Answered by | Owner of the evidence |
| --- | --- | --- | --- |
| RQ1 Performance | Using booking attributes recorded in the property management system, after excluding variables that are generated after booking, how accurately can Logistic Regression and Random Forest predict hotel booking cancellation, and how large is the gap between the interpretable model and the ensemble model? | ROC-AUC, PR-AUC, per-class precision, recall and F1 on Member 2's test set; temporal split as a robustness check | Dat (LR), Khanh (RF, Table 3) |
| RQ2 Factors | Which booking characteristics are most strongly associated with cancellation, and do the Logistic Regression odds ratios and the SHAP explanations of the Random Forest agree on them? | Odds ratios with 95% CI (with and without deposit_type); SHAP top 5 to 7 features; results per hotel | Dat (odds ratios), Khanh (SHAP) |
| RQ3 PMS use | How should the probability threshold for flagging a booking as high cancellation risk be set in a PMS, given different relative costs of an overbooking error and a missed cancellation? | Cost-optimal threshold for several C_FP:C_FN ratios; precision and recall at each | Dat (threshold table), Khanh (BIS implications) |

## Why these questions

- Published studies on the same dataset report accuracy of 96 to 98% (Gomez-Talal et al., 2025; Herrera et al., 2024, not yet confirmed from the full text), while studies with a temporal split and leakage control report ROC-AUC of about 0.76 to 0.86 (Yang & Miao, 2024). RQ1 targets this gap.
- Few papers report Logistic Regression in full (per-class metrics, odds ratios with intervals) under leakage control. RQ2 fills this and links it to the ensemble explanations.
- Ampountolas (2025) shows high precision with low recall; Liu et al. (2023) argue for profit-driven thresholds. RQ3 turns this into a decision rule.

## Wording notes

- Do not write "available at booking creation". The dataset stores values as of the day before arrival (Antonio et al., 2019a), so "recorded in the PMS, excluding variables generated after booking" is the accurate description.
- Use "associated with" for odds ratios and SHAP values, not "causes". The brief deducts marks for reading importance as cause.
- If the paper runs out of space, RQ3 can become one paragraph in the Discussion.

## Threshold evidence already available for RQ3 (LR, training out-of-fold predictions)

| C_FP : C_FN | Cost-optimal threshold |
| --- | --- |
| 1 : 3 | 0.32 |
| 1 : 2 | 0.35 |
| 1 : 1 | 0.48 |
| 2 : 1 | 0.61 |
| 3 : 1 | 0.69 |
| 5 : 1 | 0.69 |

The team still has to agree which cost ratio is realistic and justify it.

Scope note: the brief limits Track 2 classification to a decision tree, random forest or logistic regression. The team dropped XGBoost; RQ1 compares LR and RF, with a decision tree as an additional model in Table 3.
