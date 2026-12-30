# Week 04 Test Report

| Case | Test | Expected | Actual | Result |
|---|---|---|---|---|
| W4-01 | Iris walkthrough | Evaluate held-out rows | 112 train, 38 test; accuracy 0.8947; macro-F1 0.8968 | PASS |
| W4-02 | Wine split | Stratified 75/25 | 133 development, 45 test | PASS |
| W4-03 | Depths 1, 3, 5 | Same folds and compare scores | Saved in depth_comparison.csv | PASS |
| W4-04 | Depth/leaf grid | Tune on development folds | Depth 3, leaf 2 selected | PASS |
| W4-05 | Confusion matrix | Total equals test count | 45 = 45 | PASS |
| W4-06 | Single row | One valid prediction | One prediction | PASS |
| W4-07 | Empty batch | Raise ValueError | ValueError | PASS |
| W4-08 | Numeric example | MAE 0.5 | MAE 0.5, MSE 0.375, RMSE 0.6124, R2 0.8983 | PASS |

Depth 1 train/development macro-F1: 0.5259/0.5019. Depth 3: 0.9983/0.9130. Depth 5: 1.0000/0.9052. Selected grid configuration: depth 3, min_samples_leaf 2. Held-out accuracy and macro-F1: 1.0000. A depth-1 development out-of-fold mistake was actual class_2 predicted class_0. The final tree made no errors on this particular test split. Test data was not used for tuning. Wine is a small educational dataset, so a perfect score on one split does not prove generalization.
