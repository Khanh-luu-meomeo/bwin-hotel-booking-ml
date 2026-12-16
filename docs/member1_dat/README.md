# Member 1 (Dat): Logistic Regression, research questions and literature

This folder holds Member 1's work for the BWIN final assignment (Track 2, hotel booking cancellation). The code and results live in two other places in the repository:

| What | Where |
| --- | --- |
| Logistic Regression notebook (T-07) | `notebooks/02_(DAT)_logistic_regression.ipynb` |
| Results, tables and 300 DPI figures | `member1_lr_results/` |
| Shared prediction file for Member 3 | `outputs/predictions/lr_predictions.csv` |
| Research questions (T-03) | `docs/member1_dat/RESEARCH_QUESTIONS.md` |
| Literature table and reference list (T-01, T-13) | `docs/member1_dat/LITERATURE_REVIEW_TABLE.md`, `docs/member1_dat/REFERENCES_APA7_MEMBER1.md` |
| Outline for Introduction, Related work and Abstract (T-12) | `docs/member1_dat/T12_WRITING_OUTLINE.md` |
| Method issues the team needs to decide on | `docs/member1_dat/METHOD_NOTES_FOR_TEAM.md` |
| Review of Member 3 T-05 framework, with fixes | `docs/member1_dat/REVIEW_OF_M3_T05.md` |
| Vietnamese ready-to-use summary for the team | `docs/member1_dat/README_VI.md` |
| Audit of every member's outputs against the brief (14 Dec) | `docs/member1_dat/TEAM_AUDIT_2026-12-14.md` |
| Third audit on main, independent checks, effect of repeated test rows (16 Dec) | `docs/member1_dat/TEAM_AUDIT_2026-12-16.md` |
| Team decisions checked against the repository, and the Track 2 brief checklist (16 Dec, Vietnamese) | `docs/member1_dat/TEAM_DECISIONS_AND_BRIEF_CHECKLIST.md` |

## Task status

| Task | Status | Still open |
| --- | --- | --- |
| T-03 Research questions | Final draft in `RESEARCH_QUESTIONS.md`; RQ1 compares LR and RF (DT as an extra model), within the brief's Track 2 method list | Approval by Chau and Khanh |
| T-07 Logistic Regression | Notebook runs end to end on Member 2's split; outputs committed | Dat re-runs it locally and writes the interpretation himself |
| References rows 2 to 8 | Filled in the team sheet; all 7 DOIs checked on Crossref | Full-text reading of the papers marked ABS or SEC |
| T-13 Reference review | Rows 1 to 17 checked on Crossref; two citations corrected in the sheet; row 17 has no Crossref record; 15 more checked candidates in `REFERENCES_APA7_MEMBER1.md` | Done 16 Dec: 22 kept entries, 18 from 2022 or later (81.8%); rows 17 and 22 marked excluded; two method papers added |
| T-12 Introduction, Related work, Abstract | Outline with sources per paragraph | The text itself, written by Dat; the abstract needs Khanh's comparison table |

## How to run the notebook

1. Install Python 3.10 or later with `numpy`, `pandas`, `scipy`, `scikit-learn` (1.1 or later), `statsmodels`, `matplotlib`, `joblib`, `jupyter`.
2. Open `notebooks/02_(DAT)_logistic_regression.ipynb` from the repository root or from `notebooks/`. It reads `member2_preprocessing_results/` and needs no raw CSV.
3. Run all cells. A full run takes about 8 minutes on a laptop (the grid search is most of it).

The committed run used scikit-learn 1.9.1 and statsmodels 0.15.0. Record your own versions when you re-run.

## Design

| Step | Choice | Why |
| --- | --- | --- |
| Data | Member 2's matrices: 95,605 train and 23,785 test rows, 388 encoded columns | All models are compared on the same rows and features |
| Baseline | Majority-class Dummy | The brief requires a simple baseline |
| Cross-validation | 5-fold StratifiedGroupKFold on the training set; groups are identical feature profiles; imputation, scaling and encoding refit inside each fold | 32,507 training rows repeat the feature profile of an earlier row; without groups they would sit in both training and validation folds |
| Tuning grid | C in {0.01, 0.1, 1, 10}, L1 or L2, class_weight None or balanced; solver liblinear | Regularisation strength and type, plus the imbalance option |
| Selection rule | Highest CV ROC-AUC; among configurations within 0.001 of it, prefer class_weight=None | Re-weighting barely changes ranking but distorts probabilities (van den Goorbergh et al., 2022) |
| Threshold | Chosen on out-of-fold training predictions: F1-optimal (0.358) and cost-optimal for C_FP:C_FN = 2:1 (0.61) | The test set is used once, at the end |
| Inference | Unpenalised statsmodels logit with agent-clustered standard errors, with and without deposit_type | Confidence intervals are not valid for penalised coefficients |
| Robustness | Temporal split (train 2015 to 2016, test 2017); without deposit_type; rare agents grouped; per hotel | The main split is random and deposit_type behaves oddly (see method notes) |
| Seed | 42 | Reproducibility, as the brief requires |

Chosen model: C = 0.1, L2 penalty, class_weight = None. CV ROC-AUC 0.831 (SD 0.006). The F1-optimal threshold is 0.3576, reported as 0.358.

## Main results (test set, 23,785 bookings)

| Model and threshold | Precision (cancelled) | Recall (cancelled) | F1 (cancelled) | Specificity | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Dummy (majority class) | 0.000 | 0.000 | 0.000 | 1.000 | 0.500 | 0.373 |
| LR, threshold 0.50 | 0.848 | 0.484 | 0.616 | 0.949 | 0.826 | 0.796 |
| LR, threshold 0.358 (operating point) | 0.656 | 0.719 | 0.686 | 0.776 | 0.826 | 0.796 |
| LR, threshold 0.61 (cost ratio 2:1) | 0.957 | 0.388 | 0.552 | 0.990 | 0.826 | 0.796 |

Per class at threshold 0.358: not cancelled P 0.823, R 0.776, F1 0.799; cancelled P 0.656, R 0.719, F1 0.686; macro F1 0.743.

Bootstrap 95% intervals (2,000 resamples): ROC-AUC 0.826 [0.821, 0.832]; F1 (cancelled, 0.358) 0.686 [0.679, 0.694]; recall 0.719 [0.710, 0.728].

| Robustness check | ROC-AUC |
| --- | --- |
| Main model | 0.826 |
| Temporal split, test year 2017 | 0.797 |
| Without deposit_type | 0.805 (difference -0.021 [-0.024, -0.018]) |
| Agents with fewer than 50 bookings grouped | 0.826 |
| City Hotel only | 0.831 |
| Resort Hotel only | 0.799 |

Calibration: class_weight=None gives Brier 0.152 and ECE 0.020; the balanced alternative gives Brier 0.159 and ECE 0.082 at the same ROC-AUC.

These numbers come from the committed run. The paper must report the numbers from the team's own run.

## Note for Member 3 (Khanh)

`outputs/predictions/lr_predictions.csv` follows the format of `save_predictions` in `T05_evaluation_framework.py` (`test_row_id`, `y_true`, `y_pred`, `y_prob`) and passes `verify_predictions_alignment`. `y_pred` uses the threshold 0.358 chosen on training data, not 0.5, so pass `threshold=0.358` to `evaluate_test_predictions`. The other points are in `REVIEW_OF_M3_T05.md`.

`member1_lr_results/lr_test_predictions.csv` holds the same probabilities with the original row index and both thresholds.

## Generative AI disclosure (for the team's disclosure note)

Claude (Anthropic) was used to search for and check literature (DOIs against Crossref), to draft and debug the notebook code, to run the code to verify that it works, and to draft the working documents in this folder. Under the course rules, the interpretation of the results and the paper text must be written by the team. Dat re-runs the notebook and writes the interpretation himself. This note should be summarised in the paper's AI disclosure.
