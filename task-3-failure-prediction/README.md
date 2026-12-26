# Task 3: Equipment Failure Prediction

Run: `pip install -r requirements.txt && python train.py`

Data: AI4I 2020 Predictive Maintenance (UCI, synthetic), 10,000 rows, 3.39% failures, no missing values or duplicates.

## Code blocks
- `DROP`: removes IDs and the failure-mode flags (TWF, HDF, PWF, OSF, RNF), which would leak the target.
- `add_features`: temp_diff (heat dissipation), power_w (torque x angular speed), wear_torque (strain on a worn tool).
- Stratified 80/20 split; scaling and encoding sit inside a Pipeline, so they learn from training folds only.

## Results (test set)
| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 0.858 | 0.979 |
| Precision | 0.179 | 0.635 |
| Recall | 0.882 | 0.897 |
| F1 | 0.298 | 0.744 |
| ROC-AUC | 0.939 | 0.984 |
| Train F1 | 0.276 | 0.843 |
| 5-fold CV F1 | 0.271 | 0.748 |

## Interpretation
Of 68 test failures, Random Forest catches 61 with about 35 false alarms. Logistic Regression catches 60 with about 276. Random Forest is the better choice; Logistic Regression is easier to explain but a linear boundary underfits this data. Accuracy alone misleads: predicting "no failure" always would score about 0.966.

## Overfitting
Random Forest has a moderate gap (train F1 0.843, test 0.744). Test and CV F1 agree (0.744, 0.748), so performance is stable. Depth and leaf size are limited to control it. Logistic Regression shows no overfitting.

## Sample input and output
Input: the sensor columns in data/ai4i2020.csv. Output: outputs/ (comparison CSV, confusion matrices, run log).

Assumptions, trade-offs and improvements: [NOTES.md](NOTES.md)
