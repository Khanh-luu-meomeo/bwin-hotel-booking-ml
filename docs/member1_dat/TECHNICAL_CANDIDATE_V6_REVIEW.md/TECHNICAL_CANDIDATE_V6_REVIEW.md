# Member 1 technical candidate V6 - source and release review

**Status: working technical candidate, not a final paper or a team-approved research interpretation.**
**Review date:** 21 December 2026.
**Patch base:** main commit `c3608ed33f9a4f6491e7c87297c344c68c3fcddb`.
**AI contribution:** ChatGPT performed literature discovery, technical verification, and language editing; the team must independently read sources and write its substantive academic interpretation. No approval, source reading by the students, model refit, or final submission is certified by this note.

## Source discovery and comparison

The review addresses the provenance of the inputs, evaluation protocol, metric names, and scope of business decisions. Sources below are candidates or supporting technical documentation, not a claim that every paper has been read in full. Keep the existing Track 2 model list.

| Source / accessible evidence | Check against the candidate | Limitation or next verification |
|---|---|---|
| Antonio, de Almeida & Nunes (2019), *Hotel booking demand datasets*, Data in Brief 22, 41–49. [DOI](https://doi.org/10.1016/j.dib.2018.11.126); [data dictionary, p. 43](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=3). | The two constituent datasets describe 40,060 and 79,330 reservations with 31 fields each; the merged data add hotel identity. The DepositType field incorporates payments recorded before arrival or cancellation. | A retrospective transaction-derived field is not proven available at booking creation. Do not equate exclusion of identified later fields with full leakage-free feature availability. |
| Yang & Miao (2024), *Predicting hotel booking cancellations using tree-based neural network*, PeerJ Computer Science, [DOI](https://doi.org/10.7717/peerj-cs.2473); [methods, p. 5](https://peerj.com/articles/cs-2473.pdf#page=5). | Uses separate chronological 75/25 splits for H1 and H2, with temporal cross-validation on training data. | The group's pooled group-aware holdout and the temporal sensitivity analysis are not this protocol. Do not use cross-study AUC differences as evidence of leakage or superiority; exact literature result values must be verified from the full text. |
| Kapoor & Narayanan (2023), *Leakage and the reproducibility crisis in machine-learning-based science*, Patterns, 4(9), 100804. [DOI](https://doi.org/10.1016/j.patter.2023.100804). | General methodological basis for auditing leakage and documenting split decisions. | A generic leakage taxonomy does not prove that any specific published hotel study leaked or that the present model is free of leakage. |
| Liu, De Bock & Zhang (2025), *Explainable profit-driven hotel booking cancellation prediction based on heterogeneous stacking-based ensemble classification*, EJOR, 321(1), 284–301. [DOI](https://doi.org/10.1016/j.ejor.2024.08.026). | Publisher abstract establishes a related profit-driven and interpretable classification objective. | The group's classification-cost and illustrative flag-value exercises do not reproduce that optimization or establish realized hotel profit. Full methods and cost assumptions require reading. |
| Silvestre, Antonio & Carrasco (2026), *Navigating uncertainty: enhancing hotel cancellation predictions with adaptive machine learning*, Information Technology & Tourism, 28, 9. [Open access](https://doi.org/10.1007/s40558-025-00349-9), sections 3.1 and results. | Four Portuguese hotels and 670,343 bookings in the raw data; filters for label availability and inconsistent records; comparison of static and sliding-window models. | Different hotels, dates, eligibility, and prediction/update policy. This is context for temporal validity and data-quality choices, not a directly comparable baseline or proof of causal effects. |
| Ramos Mir, Deyá Tortella, Leoni & Nicolau (2026), *Decoding booking cancellations: Quantitative insights and theoretical advances in tourism behavior*, Tourism Management, 114, 105384. [DOI](https://doi.org/10.1016/j.tourman.2025.105384); [open repository](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/810d9c86-f74a-4687-b56e-6b88acefe914/content#page=1). | Publisher summary identifies cancellation-policy, booking-window, party and pricing factors. | Candidate for domain background; do not assert effect directions, causal estimates, or a new research gap from the abstract. Verify author name formatting and final source eligibility before citing. |
| Scikit-learn, [Average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html). | The implemented function calculates AP, not trapezoidal PR-AUC. Legacy CSV column name is retained for compatibility only. | Cite the actual package version in the research methods, not the current documentation version as if it had been used in the study. |
| Scikit-learn, [Decision-threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html). | Thresholds are decisions on classifier scores and may be tuned against an objective on validation data. | Selecting an apparent best threshold on the test set cannot constitute independent performance validation. An operational trade-off requires an explicit cost model and a well-calibrated score if interpreting it as probability. |

## Critical review of retained project evidence

| Issue | Resolution in the candidate | Release condition |
|---|---|---|
| RQ1: LR and RF versus additional DT comparator | Preserve the scoped question; report comparable metrics on the same test observations. | Team RQ agreement and consistent scope throughout paper. |
| Booking-creation timing | Document intended time and uncertainty in retained PMS variables; no unsupported claim that all inputs were recorded at creation. | Timestamp audit or clearly qualified retrospective scope. |
| Model robustness | Separate full holdout (23,785), one-per-profile (15,775), one-per-profile without Non Refund (15,589), and s8 no-repeated-original-rows (17,482). | Label each cohort and do not conflate it with a separate model refit excluding deposit_type. |
| s3 export | Four-decimal AUC export tested; existing CSV still reports both test values as 0.83. | Full s3 rerun in the correct environment before citing more digits. |
| s4 bootstrap | DT–LR ROC-AUC interval on one row per profile crosses zero. Main paired comparisons remain descriptive for the stated observational samples. | No unconditional superiority of DT over LR across metrics or populations. Row-level bootstrap is not a cluster-level guarantee. |
| RQ2: odds ratios and SHAP | Table 4 distinguishes OR direction across two LR specifications from SHAP rank; report scale, reference and intervals. | Do not infer SHAP direction from mean absolute rank or interpret associations as causal. |
| RQ3: the economic objective | Existing OOF cost-ratio threshold exercise is distinct from test-descriptive s5 value/cost assumptions. | No real monetary savings, actual overbooking event count, or deployment-optimal threshold without validated intervention/cost data. |
| Bibliographic evidence | DOI inventory 23 (18 from 2022 onward); references still require reciprocal citation, eligibility and actual reading. | Verify every source before converting reading notes into student-authored prose. |

The research-question wording has been edited only within the existing scope. The latest paper template still includes authoring placeholders; it is not appropriate to remove them or assert that the study was completed by the students.

## Repeatable validation and publication status

The V5 bundle was independently reconstructed from the base commit using verified original blob hashes. The binary-capable patch was applied to a clean, relevant source snapshot and all 20 changed paths were byte-identical to the candidate. Figure 2 was unchanged. The checks were repeated on this turn.

- Evidence reconciliation: 10/10 PASS.
- Regression tests: 4/4 PASS (includes corrupted input, missing bootstrap row, and actual four-decimal export code).
- Paper V5 DOCX/PDF: integrity and exhibits PASS; template was visually inspected across all eight rendered pages in the previous turn.
- Paper release test: 8 PASS, 4 FAIL: 37 draft-marker paragraphs, missing genuine abstract, missing keywords, and only five estimated body pages.
- Source discovery above does not establish a final research gap, add unapproved sources to the paper's bibliography, or substitute for student-authored analysis.

The user now authorizes a clearly labelled **incomplete candidate** to be published, but not misleadingly labelled as a final submission. Prefer a new isolated branch or a new file on a Member 1 branch. Do not replace main, force-push, or merge into main without further authorization. This review does not itself establish that a GitHub write succeeded; verify the returned commit and read the uploaded content.
