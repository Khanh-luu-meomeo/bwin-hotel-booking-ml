# bwin-hotel-booking-ml

BWIN Final Assignment, Track 2: Machine Learning. Team 33 (VGU Business IT 1).
Working title: *Predicting Hotel Booking Cancellations Using Machine Learning*.

| Member | Student ID | Role |
| --- | --- | --- |
| Vương Hồng Châu | 103240517 | EDA, preprocessing and split, Section 3 (contact) |
| Nguyễn Đặng Quốc Đạt | 106240045 | Research questions, literature, Logistic Regression, references |
| Lưu Ngọc Phương Khánh | 106240260 | Evaluation framework, Decision Tree, Random Forest, SHAP, PMS simulation |

## Paper template

`paper/BWIN_Team33_Paper_TEMPLATE.docx` follows the brief's format and already holds Tables 1–4, Figures 1–2, the APA 7 reference list and the contribution table. Yellow boxes are notes to delete; red text marks the sections the team writes. Rebuild with `node paper/build.js` (needs the `docx` npm package).

## Run order

Each step reads only files committed by the step before it. Seed 42 everywhere.

| Step | File | Writes |
| --- | --- | --- |
| 1. EDA | `notebooks/BWIN_MEM2_01_EDA.py`, `notebooks/T10_EDA_300DPI.py` | `member2_eda_results/` |
| 2. Preprocessing and split | `notebooks/BWIN_MEM2_02_Preprocessing.py` | `member2_preprocessing_results/` |
| 3. Shared evaluation code | `T05_evaluation_framework.py` | (imported by steps 5 and 6) |
| 4. Logistic Regression | `notebooks/02_(DAT)_logistic_regression.ipynb` | `member1_lr_results/`, `outputs/predictions/lr_predictions.csv` |
| 5. Decision Tree and Random Forest, Table 3 | `notebooks/T08_(KHANH)_dt_rf_modeling.ipynb` | `member3_rf_dt_results/`, `outputs/predictions/dt_predictions.csv`, `outputs/predictions/rf_predictions.csv` |
| 6. SHAP and PMS threshold simulation | `notebooks/T09_(KHANH)_shap_pms_analysis.ipynb` | `member3_t09_shap_pms_results/` |
| 7. Paper Tables 1 and 2, Figure 1 | `paper_exhibits/make_exhibits.py` | `paper_exhibits/` |
| 8. Check: metrics without repeated test profiles | `checks/test_duplicate_sensitivity.py` | `checks/test_duplicate_sensitivity.csv` |
| 9. Supplementary: overfitting, illustrative tree, lead_time linearity, model-difference bootstrap, PMS cost sensitivity, complexity curves, gradient-descent LR, anomaly and duplicate sensitivity, total/component coefficients | `supplementary/s1_...py` to `s9_...py` (see `supplementary/README.md`) | `supplementary/results/` |

Library versions used for the committed results: scikit-learn 1.9.1 and statsmodels 0.15.0 (step 4); scikit-learn 1.6.1 and shap 0.54.1 (steps 5 and 6). `member2_preprocessing_results/preprocessor.joblib` loads only in the scikit-learn version that saved it, so steps 4 to 6 rebuild the same preprocessor in code and refit it on the training data.

## Where each paper exhibit comes from

| Exhibit | Source file |
| --- | --- |
| Table 1 Dataset | `paper_exhibits/table1_dataset.csv` |
| Figure 1 Pipeline | `paper_exhibits/fig1_pipeline_300dpi.png` |
| Table 2 Preprocessing steps | `paper_exhibits/table2_preprocessing_steps.csv` |
| Table 3 All metrics, all models | `member3_rf_dt_results/table3_comparison_threshold_tF1.csv` and `..._050.csv` |
| Figure 2 Confusion matrices | `member3_rf_dt_results/figures/fig_t08_confusion_matrices_300dpi.png` |
| Table 4 LR odds ratios | `member1_lr_results/table4_odds_ratios_with_without_deposit.csv` |
| SHAP and PMS figures | `member3_t09_shap_pms_results/figures/` |
| EDA figures | `member2_eda_results/*_300dpi.png` |
| Overfitting table (train, CV, test) | `supplementary/results/s1_overfitting_check.csv` |
| Illustrative depth-3 tree | `supplementary/results/fig_s2_shallow_tree_300dpi.png` |
| lead_time linearity check | `supplementary/results/fig_s3_lead_time_linearity_300dpi.png` |
| Model differences with confidence intervals | `supplementary/results/s4_model_comparison_bootstrap.csv` |

## Working documents

- `docs/SECTION3_DATA_METHODOLOGY_DRAFT.md`: Section 3 draft (Châu)
- `docs/member1_dat/`: research questions, literature table, references, method notes, team audits (Đạt)

## Data

Hotel Booking Demand dataset, Antonio, N., de Almeida, A., & Nunes, L. (2019a), *Data in Brief, 22*, 41–49, https://doi.org/10.1016/j.dib.2018.11.126 (CC BY 4.0).
