# Team 33 | Editorial and technical release, 26 December 2026

Source of truth: [live report](https://docs.google.com/document/d/1cb0R6sIT-QO9f7hT-YmV0AOR75mgIUOKnO2gH4vveJ8/edit), editorial revision AIABs58DKGfpT-FFdenp7fYwmG9J0DQrzEgZJgSPWJVQVhbE5ux8mIuQMSQd1qjzAnC7Mcopr6UxLwjHG5jSszUqUwsEuJsh7qFwiKmdqA. Base commit 73ac2c776841a40317b4224d7947428f6a4bc411.

- Word and PDF exported from this revision (8 main pages, 10 total, 21 cited references, 5 tables including contributions, 2 figures).
- Edited 16 passages: literature organisation, distinction between observation and decision times, precise PMS threshold, RQ2 conclusion from existing Table 4 findings, ethics and AI disclosure. Model results unchanged.
- Technical repair: preserve simulation threshold precision in T05; re-run T09 PMS table, segment table and dense-grid figure from the four verified source files at base commit. The simulation compares both methods at a common 0.357 threshold, not their exact model-specific F1 thresholds.
- RF Non Refund share 27.39%; LR 28.47% at 0.357. RF costs per 1,000 at 1:2, 1:1, 2:1, 3:1: 321.2, 230.9, 371.5, 512.1. All 28 CSV rows pass independent count checks, all 18 pooled rows pass cost and deposit-share checks. Regression test: `PYTHONPATH=. python -m unittest discover -s checks -p 'test_pms_threshold_precision.py'`.
- T09 notebook PMS cell and figure output refreshed; SHAP cells preserved, not rerun. Main model scores and predictions retained. The preceding independent audit reproduced all three sets of test labels; full modern CV grid showed version-dependent DT tuning (scikit-learn 1.8 altered SGKF shuffle). Recreate the historical environment for exact CV.
- Limitations: raw dataset cleaning and SHAP were not independently rerun; the assignment's dynamic page was not accessible, so formatting checks use the handover checklist. The two conference publications need confirmation of eligibility if the lecturer requires journal-only papers. No formal submission or claim of whole-team sign-off. Students remain responsible for their own analysis and AI disclosure.

The archive contains repository-relative paths; apply on a branch based on the pinned commit. Do not extract over a divergent branch without reviewing changes. The report is edited and verified, not an assertion of instructor approval.
