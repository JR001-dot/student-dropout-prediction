# Student Non-Completion Prediction

Predicting which students will not complete their course, in three stages as more data becomes available.

**Origin:** University of Cambridge Data Science Career Accelerator coursework (2024-25). **Data:** source anonymised and not included in this repository. Notebook outputs are cleared to protect the source data; the figures below come from the original run.

## What was done
- 25,059 students; non-completion rate about 14.5%.
- Three stages: applicant and course data (16 columns), plus engagement data (18), plus academic performance (21).
- Per stage: XGBoost (RandomizedSearchCV) and a Keras neural network; SMOTE tested for class imbalance; threshold tuning.

## Results - XGBoost, non-completer class
| Stage | F1 | F1 with SMOTE | ROC AUC |
|---|---|---|---|
| 1 - applicant data | 0.614 | 0.524 | 0.879 |
| 2 - + engagement | **0.650** | 0.609 | 0.914 |
| 3 - + academic results | 0.879 | 0.880 | 0.998 |

- SMOTE did not help in stages 1 and 2.
- Stage 3's near-perfect AUC suggests the academic-performance data may already encode the outcome (leakage) and needs checking before it is used for early warning. Stage 2 is the realistic early-warning result.

## Correction (2026)
The original evaluation coded predicted non-completers as 1 while the true label was 0, which inverted the threshold-based metrics and printed AUC as 1 minus the true value. The notebook code is now corrected. The F1 values above come from the unaffected `model.predict` cells; the AUC values are the corrected values derived from the original output. Neural-network and tuned-threshold results need a re-run and are not quoted.

## Tech stack
Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn (SMOTE), TensorFlow/Keras, Matplotlib

## Repository
- `student_dropout_prediction.ipynb`
- `requirements.txt`

---

**Author:** Raquel J. | [rjdatavoyage.co.uk](https://rjdatavoyage.co.uk)
