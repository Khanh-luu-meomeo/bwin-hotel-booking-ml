# T-12 Outline: Introduction, Related work, Abstract

This is a plan of points and sources, not text for the paper. The course rules do not allow generative AI to produce the substance of the work, so Dat writes the sentences himself. Page budget from the brief: Introduction 0.75 page, Related work 1.25 pages.

## 1. Introduction (3 paragraphs)

| Paragraph | Points to cover | Sources |
| --- | --- | --- |
| 1. Problem | Cancellations distort demand forecasts and revenue; hotels respond with overbooking and stricter cancellation policies | Antonio et al. (2019b, 2019c); Liu et al. (2023) |
| 2. Why an interpretable model | Many studies report very high accuracy with complex models; managers also need to know which factors are associated with cancellation and which threshold to act on | Herrera et al. (2024); Gomez-Talal et al. (2025) |
| 3. Contribution and questions | State RQ1 to RQ3, the dataset and the structure of the paper | Antonio et al. (2019a); `RESEARCH_QUESTIONS.md` |

## 2. Related work (3 subsections, ending with the gap)

| Subsection | Compare, do not just list | Sources |
| --- | --- | --- |
| 2.1 Cancellations in revenue management | What decisions the prediction supports; from statistical models to decision support systems; profit-driven thresholds | Antonio et al. (2019b, 2019c); Sanchez-Medina and C-Sanchez (2020); Liu et al. (2023) |
| 2.2 Machine learning results | Group by evaluation design: very high accuracy (Herrera, Gomez-Talal) versus temporal split with AUC 0.76 to 0.86 (Yang and Miao); high precision with low recall (Ampountolas); penalised regression in a hybrid model (Chen) | Chen et al. (2023); Yoo et al. (2024); Herrera et al. (2024); Yang and Miao (2024); Gomez-Talal et al. (2025); Ampountolas (2025) |
| 2.3 Method issues and the gap | Leakage (country, fields updated until arrival); class-imbalance corrections distort probabilities; LR in service industries. Gap: few studies report LR fully under leakage control, per class, with odds ratios and a cost-based threshold | Kapoor and Narayanan (2023); van den Goorbergh et al. (2022); Dinh et al. (2026); Yang and Miao (2024) |

## 3. Abstract (150 to 200 words, written last)

Required elements in this order: problem (one sentence); data and method (119,390 bookings; LR compared with Random Forest, a decision tree or other agreed model, and a majority-class baseline; grouped split; leakage control); results with numbers (ROC-AUC per model, recall of the cancelled class, temporal-split result); main factors; implication for managers. Take the numbers from the team's own run and Khanh's comparison table. Keywords (4 to 6), for example: hotel booking cancellation; logistic regression; data leakage; revenue management; decision threshold.

## 4. Video, minutes 2 to 4 (Dat's segment)

1. Say your name when your part starts.
2. Two sentences: earlier studies report very high accuracy; under leakage control, AUC is about 0.76 to 0.86.
3. One slide with a three-column table: study, evaluation design, result. The same table must appear in the paper.
4. One sentence on the gap, then hand over to the research questions.

## 5. Checklist before handing the text to Khanh (T-15)

- Every claim about a paper matches what you read in its full text, not only this outline.
- Every citation is in the reference list and every reference is cited.
- "Associated with", not "causes", for odds ratios and SHAP.
- No figure or table on a slide that is not in the paper.
