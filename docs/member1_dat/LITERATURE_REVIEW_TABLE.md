# Literature table, Member 1 (references rows 2 to 8)

Verification level: **FT** full text read; **ABS** checked against the abstract or official record only; **SEC** figure taken from a secondary source, to be confirmed in the full text before citing. Every DOI below resolves on Crossref to the paper named. Journal indexing (Scopus, Web of Science) must be checked on the current lists, as the brief requires.

## Summary

| # | Reference | Venue | Level | Use in the paper |
| --- | --- | --- | --- | --- |
| 1 | Antonio et al. (2019a) | Data in Brief | FT | Data source, variable dictionary, ethics statement (anonymised, CC BY 4.0) |
| 2 | Chen et al. (2023) | Decision Support Systems | ABS, SEC | Penalised (Lasso) regression and feature interactions |
| 3 | Yoo et al. (2024) | Journal of Hospitality and Tourism Technology | ABS | ML comparison in hospitality; ensemble result |
| 4 | Herrera et al. (2024) | Expert Systems | ABS, SEC | Very high accuracy on the same dataset; example for the evaluation gap |
| 5 | Yang & Miao (2024) | PeerJ Computer Science | FT | Temporal split, leakage control, realistic AUC benchmark |
| 6 | Gomez-Talal et al. (2025) | IEEE Access | ABS | Stacking with LR as a base model; SHAP drivers |
| 7 | Ampountolas (2025) | Journal of Revenue and Pricing Management | ABS | Precision and recall trade-off; independent dataset |
| 8 | Antonio et al. (2019b) | Data Science Journal | ABS | Business value of prediction in a live decision support system (foundational) |

Row 1 in the team sheet (Antonio et al., 2019a) was entered by another member; it is listed here because the other entries depend on it.

## Details

| # | Objective | Data | Method | Reported results | Limitations | How we use it |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Publish two real hotel datasets for cancellation modelling | Resort hotel (Algarve) 40,060 and city hotel (Lisbon) 79,330 bookings; 31 variables; arrivals 1 July 2015 to 31 August 2017 | Extracted from the PMS; values taken from the change log as of the day before arrival | No model. Overall cancellation 37.0%; city about 41.7%, resort about 27.8% | Two Portuguese hotels; some fields (deposit type, booking changes) can be updated until arrival or cancellation; reservation status is the outcome itself | Data section, Table 1, leakage list, ethics statement |
| 2 | Combine ML with a probability model and interpretable feature interactions | Two real datasets from different sources (details in full text) | Bayesian network integrated with Lasso regression; interaction analysis | Abstract: significant improvement; interaction features most important. Independent re-run by Yang & Miao (2024): AUC 0.7895 and 0.7943 on a temporal test set | Not read in full; unclear whether the Lasso is logistic | Supports trying L1 and interactions |
| 3 | Predict cancellations and identify main factors | Not stated in the abstract | Three classifiers compared | Abstract: XGBoost alone, and an ensemble of SVM, Random Forest and XGBoost, predict cancellation accurately | Abstract only; online 2023, issue 2024 | Related work, ML in hospitality |
| 4 | Classification models for booking cancellation | Resort and city hotel in Portugal (same dataset as ours, per the 2023 preprint) | Several ML models | Abstract: deep neural network and XGBoost most suitable. XGBoost accuracy about 0.983 (secondary source only) | Split and leakage control not checked; 0.983 not yet confirmed | Example of very high accuracy on the same data |
| 5 | Tree-based neural network for tabular data | Antonio data, 75/25 temporal split (resort test 5 March to 31 August 2017, 10,015 rows; city test 25 March to 31 August 2017, 19,832 rows); time-series cross-validation | Removed country (confirmed only at check-in), assigned and reserved room type, parking spaces and date variables | Test ROC-AUC 0.8554 (resort, TNN1) and 0.8370 (city, TNN2); GB, XGB, RF 0.764 to 0.784; BN-Lasso 0.79. TNN1 on resort: recall 0.995, specificity 0.2228, precision 0.3743 (threshold not stated) | No plain LR baseline; complex model. Journal: received 10 April 2024, accepted 11 October 2024 after three review rounds | Benchmark for leakage-controlled AUC; shows why the threshold matters |
| 6 | Interpretable forecasting with stacked generalisation | Not stated in the abstract | Linear, tree-based, non-linear and deep learning base models with a meta-model; Tree SHAP | Abstract: accuracy 96%; drivers are location, room type and customer segment; cancellations can cost about 20% of revenue (cited estimate) | Split protocol not checked; country may leak | LR as interpretable baseline; compare SHAP drivers with our odds ratios |
| 7 | Compare ML models for cancellation | 209,545 bookings (46,070 cancelled) from a four-star chain, 2015 to 2019 | XGBoost, Ridge, KNN, Naive Bayes, hybrid XGBoost-Ridge | Abstract: XGBoost and Ridge precision 97.65% and 95.65% with low recall; KNN and the hybrid better recall; Naive Bayes balances both | Abstract only; unclear whether Ridge is logistic | Main argument against reporting precision or accuracy alone |
| 8 | Decision support system that predicts cancellations in production | PMS data of two hotels | Automated ML with time-weighted training | Abstract: over 84% accuracy, 82% precision, 88% AUC; cancellations reduced by 37 percentage points | Prototype, two hotels | Business case in the Introduction (foundational) |

## Preprint used for cross-checking (not counted toward the 20 references)

Nudrat and Rahaman (2026, Research Square) use the same dataset with an out-of-time split. They find that almost all non-refundable bookings are recorded as cancelled and treat this as a recording pattern (our own count on Member 2's training split: 99.8% city, 96.7% resort). Their Logistic Regression reaches ROC-AUC 0.778 (city) and 0.761 (resort) after removing three variables that accrue after booking. Cite only with the label "preprint".
