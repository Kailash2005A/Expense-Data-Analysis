# Week 03 — Test Report

## Execution verification
Both Week 3 Python scripts were executed successfully from start to finish in a local Python environment (Python 3.13.5, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0). The independent practical completed without an exception and regenerated the CSV results, classification report, run summary and practical output.

## Test cases

| Case | Input / check | Expected behavior | Actual result | Status |
|---|---|---|---|---|
| CLS-01 | Wine held-out set (45 rows) | One class prediction per row | Accuracy 0.9778; macro F1 0.9765 | PASS |
| CLS-02 | One Wine row | One prediction | Shape (1,) | PASS |
| CLS-03 | Empty Wine batch | Reject empty batch | ValueError raised | PASS |
| REG-01 | Synthetic held-out set (5 rows) | Finite numeric predictions | MAE 1.028 minutes | PASS |
| REG-02 | One delivery row | One numeric prediction | Shape (1,) | PASS |
| REG-03 | Empty delivery input | Reject empty input | ValueError raised | PASS |
| REG-04 | Negative distance | Reject invalid input | ValueError raised | PASS |
| REG-05 | Zero distance and weight | Accept numeric boundary values | Accepted | PASS |
| REG-06 | Duplicate delivery rows | Same deterministic prediction | Predictions matched | PASS |
| REG-07 | Incorrect feature count | Reject malformed shape | ValueError raised | PASS |
| REG-08 | NaN feature | Reject non-finite value | ValueError raised | PASS |

## Model comparison observations
- Wine: RBF SVM had the highest mean five-fold development macro-F1 (0.9924); held-out accuracy was 0.9778.
- Synthetic delivery regression: Linear Regression had the lowest mean five-fold development MAE (1.0507 minutes); held-out MAE was 1.0280 minutes.
- Diabetes: validation comparison is recorded in `outputs/diabetes_validation_results.csv`.

## Reproducibility
From the `week-03` directory, install dependencies with `python -m pip install -r requirements.txt`, then run `python lesson.py` and `python supervised_prediction_comparison.py`. Both scripts completed successfully in the verification environment.

## Limitations
Wine and Diabetes are small teaching experiments. The delivery dataset is synthetic and contains only 20 fictional rows. These results do not establish performance on a real store, medical setting or production deployment.
