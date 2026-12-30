# Week 04 — Evaluation and Decision Tree

## Purpose and limitations
This project reproduces the Iris decision-tree walkthrough and completes the independent Wine decision-tree experiment. It demonstrates stratified splitting, cross-validation, depth and leaf-size selection, confusion matrices, per-class metrics, a class-error explanation, and a separate regression-metric calculation. Iris and Wine are small teaching datasets; these results do not establish production performance.

## Data provenance
- Walkthrough: scikit-learn built-in Iris dataset loaded with `load_iris()`.
- Independent classification: scikit-learn built-in Wine dataset loaded with `load_wine()`.
- Regression: four numeric actual/predicted values defined directly in `decision_tree_evaluation.py`.
No external dataset download is required.

## Dependencies and setup
Python 3.10+ is recommended. Install NumPy, pandas and scikit-learn:
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Execution order
Run from this directory (`week-04/`):
```bash
python walkthrough_reproduction.py > outputs/walkthrough_console.txt
python decision_tree_evaluation.py > outputs/decision_tree_evaluation_console.txt
```
The scripts create the `outputs/` directory when needed. The first command saves the Iris walkthrough output; the second creates the Wine comparison/grid tables, held-out confusion matrix, per-class scores, predictions, selected tree, and JSON run summary. The shell redirection saves the console logs. The committed output files in this folder are the recorded successful run evidence.

## Independent Wine experiment
The built-in Wine dataset has 178 rows, 13 numeric features and three target classes. A stratified 75/25 split with random_state=42 produces 133 development rows and 45 held-out test rows. Depths 1, 3 and 5 are compared on identical five-fold stratified development folds. A separate grid tests depths 1, 2, 3, 4, 5 and unrestricted trees with min_samples_leaf values 1, 2 and 4. Selection uses development-fold macro-F1 only; lower fold standard deviation is the tie-breaker. The selected model is refit on all development rows and evaluated once on the held-out test set.

## Recorded results
Mean training/development macro-F1:
- Depth 1: 0.5259 / 0.5019
- Depth 3: 0.9983 / 0.9130
- Depth 5: 1.0000 / 0.9052

The best grid configuration is depth 3 and min_samples_leaf 2 (development macro-F1 0.9195). On this fixed held-out split, accuracy and macro-F1 are both 1.0000; the confusion matrix totals 45. The depth-1 out-of-fold development example classified an actual class_2 sample as class_0. A shallow tree may underfit because it cannot represent sufficiently complex class boundaries. A perfect result on this one small test split does not guarantee future performance.

## Regression example
Actual values are [3, 5, 2, 7] and predictions are [2.5, 5.5, 2, 6]. The recorded metrics are MAE 0.5, MSE 0.375, RMSE 0.6124 and R-squared 0.8983.

## Test-set discipline and limitations
Depth/leaf selection uses development folds only. The held-out test set is evaluated after selection and is not used for tuning. The code checks prediction shape, valid class membership, confusion-matrix total, single-row prediction, empty-batch rejection, manual precision/recall and the MAE calculation. Results can vary with other splits; trees can be unstable and these small teaching datasets are not representative of all real-world data.
