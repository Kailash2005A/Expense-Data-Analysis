# Week 04 Test Report

Tests were run with Python and the dependencies in `requirements.txt`. The test cases below record actual script/check outcomes. `PASS` means the observed result matched the expected result.

| Case ID | Input / condition | Expected result | Actual result | Result |
|---|---|---|---|---|
| W4-01 | Built-in Iris dataset; stratified 75/25 split, seed 42, max_depth=3 | 112 train rows, 38 test rows; confusion matrix and metrics saved | 112/38; accuracy 0.8947; macro-F1 0.8968; matrix saved | PASS |
| W4-02 | Built-in Wine dataset; stratified 75/25 split, seed 42 | 133 development rows and 45 held-out rows | 133 development, 45 held-out | PASS |
| W4-03 | Wine development folds; max_depth values 1, 3, 5 | Training and development macro-F1 means recorded for each depth | All three rows saved in outputs/depth_comparison.csv | PASS |
| W4-04 | Wine development folds; depth grid 1,2,3,4,5,None and leaf sizes 1,2,4 | Best configuration selected without using held-out test data | Depth 3, min_samples_leaf 2; development macro-F1 0.9195 | PASS |
| W4-05 | Predict all 45 held-out Wine rows | Confusion-matrix sum must equal 45 | Matrix total = 45; accuracy and macro-F1 = 1.0000 | PASS |
| W4-06 | First held-out row passed to fitted model | One prediction returned | One prediction returned | PASS |
| W4-07 | Empty feature batch with shape (0, 13) | Model rejects invalid empty batch with ValueError | ValueError raised as expected | PASS |
| W4-08 | Class_0 held-out labels and predictions | Manual precision/recall equal scikit-learn calculations | Precision 1.0000 and recall 1.0000; matched | PASS |
| W4-09 | Actual [3,5,2,7], predicted [2.5,5.5,2,6] | MAE equals 0.5 | MAE 0.5; MSE 0.375; RMSE 0.6124; R² 0.8983 | PASS |
| W4-10 | Depth-1 out-of-fold prediction on development data | Record a real class error if one occurs | Actual class_2 predicted class_0 | PASS |
| W4-11 | Change only tree depth in controlled comparison (same folds/seed) | Compare depths 1,3,5 while holding other settings constant | Same split/folds/seed used; depth comparison saved | PASS |
| W4-12 | Empty-batch boundary/failure input | No silent acceptance of empty input | ValueError observed and captured by validation check | PASS |

## Error interpretation
The depth-1 tree's recorded out-of-fold error is an actual class_2 sample predicted as class_0. A tree limited to one split level has limited capacity to represent the dataset's class boundaries, so it can underfit. This error is from development cross-validation, not from the final held-out test set.

## Evidence files
See `outputs/` for the depth comparison, candidate grid, Iris and Wine confusion matrices, per-class scores, held-out predictions, selected tree, JSON summary and console logs.

## Limitations
The datasets are small built-in educational datasets. The final Wine test split happened to score perfectly, but that does not guarantee generalization to new populations or other data splits. No external dataset or hidden download was used.
