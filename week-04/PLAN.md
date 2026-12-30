# Week 04 implementation plan

1. Inputs: built-in Iris data for walkthrough reproduction; built-in Wine data for the independent decision-tree experiment; a four-value numeric actual/predicted example for regression metrics.
2. Expected outputs: walkthrough confusion matrix and scores; Wine depth comparison and depth/leaf grid; selected-tree confusion matrix, macro-F1 and per-class scores; a real shallow-tree class error; regression MAE/MSE/RMSE/R².
3. Order: run walkthrough first; split Wine data stratified; compare depths 1, 3 and 5 on identical development folds; tune depth/leaf grid on development folds only; fit selected model; evaluate held-out test once; run checks and save evidence.
4. Dependencies: Python 3.10+, NumPy, pandas and scikit-learn. No external data download is required.
