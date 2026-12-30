# Week 04 — Evaluation and Decision Tree

## Purpose and limitations
This project reproduces a compact classification walkthrough and completes the independent decision-tree depth experiment. It demonstrates stratified splitting, cross-validation, tree-depth and leaf-size selection, confusion-matrix interpretation, per-class metrics and a separate numeric regression-metric example. Iris and Wine are small teaching datasets, so results do not establish production performance.

## Data provenance
The walkthrough uses scikit-learn's built-in Iris dataset via `load_iris()`. The independent task uses scikit-learn's built-in Wine dataset via `load_wine()`. The regression metric example uses four numeric actual/predicted values defined in the source. No external data download is required.

## Dependencies and setup
Python 3.10 or later is recommended. Dependencies: NumPy, pandas and scikit-learn (see `requirements.txt`).

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Execution order
1. Run `python walkthrough_reproduction.py`.
2. Run `python decision_tree_evaluation.py`.

Generated evidence is saved in `outputs/`: console logs, confusion matrices, per-class scores, candidate grid, selected tree, predictions and run summary.

## Independent experiment
The Wine dataset has 178 observations, 13 numeric features and three classes. A stratified 75/25 development/test split uses random_state=42. Depths 1, 3 and 5 are compared on identical five-fold stratified development folds. A grid over depths 1, 2, 3, 4, 5 and unrestricted trees with min_samples_leaf 1, 2 and 4 is also evaluated using development folds only. Highest mean development macro-F1 is selected, with lower fold standard deviation as tie-breaker. The selected model is refit on all development rows and evaluated once on the held-out test set.

## Actual observations
In this run, depth 1 had mean training macro-F1 0.5259 and development macro-F1 0.5019. Depth 3 had 0.9983 and 0.9130; depth 5 had 1.0000 and 0.9052. The selected grid configuration was depth 3 with minimum leaf size 2. Held-out accuracy and macro-F1 were both 1.0000 (45 test rows). A depth-1 out-of-fold development prediction misclassified one class_2 sample as class_0, showing that one split cannot express all class boundaries. A perfect score on one small held-out split is not proof of perfect generalization.

## Regression metrics
A separate four-row numeric example calculates MAE, MSE, RMSE and R-squared. The expected MAE is 0.5.

## Why the test set is not used for tuning
Depth and leaf size are selected using cross-validation on development data only. The held-out test set is used once after selection. Tuning on the test set would leak information and make the final score optimistic.

## Limitations
The Wine and Iris datasets are small built-in teaching datasets. Decision trees can be unstable and different splits can produce different results. The script checks prediction shape, valid class membership, confusion-matrix totals, one-row prediction, empty-batch rejection and manual precision/recall calculations.
