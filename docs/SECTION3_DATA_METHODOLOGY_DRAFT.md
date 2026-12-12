# Section 3 — Data and Methodology (working draft for T-11)

## Dataset and target
The study uses the Hotel Booking Demand dataset comprising 119,390 records and 32 original variables for City and Resort hotels. The dependent variable is `is_canceled` (1 = canceled, 0 = not canceled). There are 44,224 canceled reservations (37.04%) and 75,166 non-canceled reservations (62.96%). City Hotel accounts for 79,330 bookings, with a 41.73% cancellation rate; Resort Hotel accounts for 40,060 bookings, with a 27.76% cancellation rate.

## Data-quality screening
Initial exploratory analysis identified missing values in `company` (112,593), `agent` (16,340), `country` (488), and `children` (4). It also identified 31,994 rows duplicating preceding records, 180 zero-guest bookings (when all three guest counts were observed), one negative ADR, 1,959 zero ADR values, and 715 zero-night bookings. Because unique booking identifiers are unavailable, repeated records cannot definitively be classified as errors; the baseline retains them, as well as the anomalous records, with limitations explicitly recorded. Sensitivity testing of alternative exclusions remains future work.

## Prediction setup and leakage controls
The prediction target is a binary cancellation outcome evaluated using information plausibly available at booking creation. A conservative 23-variable booking-time allowlist was used. The final reservation status, status date, assigned room type, post-booking changes and derived room-change indicator were excluded. Other potentially later-updated fields were withheld pending availability verification. The total-night and total-guest fields were derived from corresponding component columns; because these variables are retained alongside their components, logistic-regression coefficients must be interpreted cautiously, preferably with regularization.

## Data partitioning and transformations
To reduce the risk that indistinguishable feature profiles appear in both partitions, a group-aware, approximate 80/20 holdout split was used rather than ordinary row-wise stratification. The split resulted in 95,605 training records (80.08%) and 23,785 test records (19.92%), with cancellation prevalences of 36.99% and 37.25%, respectively. The number of identical included-input groups overlapping the two sets was zero. Numeric missing values were imputed with training-data medians and standardized; categorical values were assigned an explicit missing category and one-hot encoded. Imputation, encoding and scaling were fit only on the holdout training partition and then applied to the test partition. The resulting matrices have 388 encoded columns and are shared by the logistic-regression and ensemble-model teams for comparable holdout evaluation.

## Evaluation and limitations
Model comparisons should report identical test-set evaluation metrics (e.g., ROC-AUC, PR-AUC, F1, precision, recall) on the same holdout observations. Formal k-fold cross-validation should refit preprocessing within each training fold rather than reusing transformations fit on the full holdout training data. The dataset comprises retrospective end-state booking records rather than a transaction-time history, so booking-time feature availability cannot be guaranteed for every column. The holdout split is not chronological and does not demonstrate prospective deployment performance. Duplicate policy and anomaly retention should be disclosed and ideally evaluated through sensitivity analyses.

## Ethical statement (working draft)
The dataset used for analysis is a publicly released, anonymized hotel booking dataset. The project does not attempt to identify individual guests or link reservations to external personal data. Model predictions represent statistical associations rather than causal findings or definitive judgements about individuals. Hotel operators should validate calibration, subgroup performance and operational harms before using the model for automated decisions.

## Citation to add in APA 7 references
António, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief, 22*, 41–49. https://doi.org/10.1016/j.dib.2018.11.126

This is a working draft: ensure integration with Member 1/3 methods, actual trained model performance, paper word count, course requirements, and reviewed sources before submission.
