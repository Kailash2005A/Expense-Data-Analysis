# Week 04 Test Report

| Case | Check | Actual result | Status |
|---|---|---|---|
| W4-01 | Iris walkthrough | 112 train, 38 test; accuracy 0.8947; macro-F1 0.8968 | PASS |
| W4-02 | Wine split | Stratified 75/25; 133 development, 45 test | PASS |
| W4-03 | Depth 1/3/5 comparison | Train/development macro-F1 saved in depth_comparison.csv | PASS |
| W4-04 | Depth/leaf grid | Depth 3, leaf size 2 selected using development folds | PASS |
| W4-05 | Confusion matrix | Total 45 equals held-out sample count | PASS |
| W4-06 | Single row | One valid prediction | PASS |
| W4-07 | Empty batch | Raises ValueError | PASS |
| W4-08 | Numeric regression | MAE 0.5, MSE 0.375, RMSE 0.6124, R2 0.8983 | PASS |

Depth 1 train/development macro-F1: 0.5259/0.5019. Depth 3: 0.9983/0.9130. Depth 5: 1.0000/0.9052. The selected grid configuration is depth 3 and min_samples_leaf 2. The held-out confusion matrix and per-class scores are in outputs/. A depth-1 development out-of-fold mistake was actual class_2 predicted class_0. The selected final tree made no errors on this particular held-out split. The test set was not used for tuning: all selection used development folds, and the held-out test was evaluated after selection. Limitation: Wine is a small teaching dataset; a perfect score on one split does not guarantee generalization.