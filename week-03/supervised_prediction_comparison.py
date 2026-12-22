"""Week 3 independent practical: supervised prediction comparison."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine, load_diabetes
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, classification_report

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

def validate_delivery_inputs(rows):
    values = np.asarray(rows, dtype=float)
    if values.size == 0:
        raise ValueError("At least one delivery row is required.")
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Expected a 2D array with distance_km and weight_kg columns.")
    if not np.isfinite(values).all():
        raise ValueError("Delivery inputs must be finite numbers.")
    if (values < 0).any():
        raise ValueError("Distance and parcel weight cannot be negative.")
    return values

# Classification: built-in Wine dataset; compare four algorithms.
wine = load_wine()
X_cls, y_cls = wine.data, wine.target
X_cls_dev, X_cls_test, y_cls_dev, y_cls_test = train_test_split(
    X_cls, y_cls, test_size=0.25, random_state=RANDOM_STATE, stratify=y_cls
)
classifiers = {
    "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "knn_5": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "rbf_svm": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
}
cls_rows = []
for name, model in classifiers.items():
    scores = cross_val_score(model, X_cls_dev, y_cls_dev, cv=5, scoring="f1_macro")
    cls_rows.append({"model": name, "validation_macro_f1_mean": float(scores.mean()),
                     "validation_macro_f1_std": float(scores.std())})
cls_results = pd.DataFrame(cls_rows).sort_values(
    ["validation_macro_f1_mean", "validation_macro_f1_std"], ascending=[False, True])
selected_cls_name = str(cls_results.iloc[0]["model"])
selected_cls = classifiers[selected_cls_name]
selected_cls.fit(X_cls_dev, y_cls_dev)
cls_test_pred = selected_cls.predict(X_cls_test)
cls_test_accuracy = accuracy_score(y_cls_test, cls_test_pred)
cls_test_f1 = f1_score(y_cls_test, cls_test_pred, average="macro")
cls_results.to_csv(OUT / "wine_validation_results.csv", index=False)
pd.DataFrame({
    "case_id": [f"CLS-{i+1}" for i in range(len(y_cls_test))],
    "actual_class": [wine.target_names[i] for i in y_cls_test],
    "predicted_class": [wine.target_names[i] for i in cls_test_pred],
    "correct": y_cls_test == cls_test_pred,
}).to_csv(OUT / "wine_heldout_predictions.csv", index=False)
cls_report = classification_report(y_cls_test, cls_test_pred,
    target_names=wine.target_names, zero_division=0)
(OUT / "wine_classification_report.txt").write_text(cls_report, encoding="utf-8")

# Regression: 20 synthetic fictional store-delivery observations.
rng = np.random.default_rng(RANDOM_STATE)
distance = np.linspace(1, 20, 20)
weight = np.array([1.2, 2.0, 0.8, 3.1, 1.5, 2.7, 1.1, 4.0, 2.2, 1.8,
                   3.5, 0.9, 2.4, 3.0, 1.4, 4.2, 2.6, 1.7, 3.3, 2.1])
delivery_minutes = 12 + 2.1 * distance + 1.8 * weight + rng.normal(0, 1.2, 20)
X_reg = np.column_stack([distance, weight])
X_reg_dev, X_reg_test, y_reg_dev, y_reg_test = train_test_split(
    X_reg, delivery_minutes, test_size=0.25, random_state=RANDOM_STATE)
regressors = {
    "dummy_mean": DummyRegressor(strategy="mean"),
    "linear_regression": LinearRegression(),
    "polynomial_degree_2": make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False), LinearRegression()),
}
reg_rows = []
for name, model in regressors.items():
    scores = -cross_val_score(model, X_reg_dev, y_reg_dev, cv=5,
                              scoring="neg_mean_absolute_error")
    reg_rows.append({"model": name, "validation_mae_mean": float(scores.mean()),
                     "validation_mae_std": float(scores.std())})
reg_results = pd.DataFrame(reg_rows).sort_values(
    ["validation_mae_mean", "validation_mae_std"])
selected_reg_name = str(reg_results.iloc[0]["model"])
selected_reg = regressors[selected_reg_name]
selected_reg.fit(X_reg_dev, y_reg_dev)
reg_test_pred = selected_reg.predict(X_reg_test)
reg_test_mae = mean_absolute_error(y_reg_test, reg_test_pred)
reg_results.to_csv(OUT / "synthetic_regression_validation_results.csv", index=False)
pd.DataFrame({
    "case_id": [f"REG-{i+1}" for i in range(len(y_reg_test))],
    "distance_km": X_reg_test[:, 0], "weight_kg": X_reg_test[:, 1],
    "actual_delivery_minutes": y_reg_test, "predicted_delivery_minutes": reg_test_pred,
    "absolute_error_minutes": np.abs(y_reg_test - reg_test_pred),
}).to_csv(OUT / "synthetic_regression_heldout_predictions.csv", index=False)

# Additional Diabetes benchmark: Dummy, linear and degree-two polynomial regression.
X_dia, y_dia = load_diabetes(return_X_y=True)
X_dia_dev, X_dia_test, y_dia_dev, y_dia_test = train_test_split(
    X_dia, y_dia, test_size=0.25, random_state=RANDOM_STATE)
dia_models = {
    "dummy_mean": DummyRegressor(strategy="mean"),
    "linear_regression": LinearRegression(),
    "polynomial_degree_2": make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False), LinearRegression()),
}
dia_rows = []
for name, model in dia_models.items():
    scores = -cross_val_score(model, X_dia_dev, y_dia_dev, cv=5,
                              scoring="neg_mean_absolute_error")
    dia_rows.append({"model": name, "validation_mae_mean": float(scores.mean()),
                     "validation_mae_std": float(scores.std())})
pd.DataFrame(dia_rows).sort_values("validation_mae_mean").to_csv(
    OUT / "diabetes_validation_results.csv", index=False)

# Shape, finite-value, class-membership and boundary checks.
assert cls_test_pred.shape == y_cls_test.shape
assert set(np.unique(cls_test_pred)).issubset(set(np.unique(y_cls)))
assert reg_test_pred.shape == y_reg_test.shape and np.isfinite(reg_test_pred).all()
single_cls_shape = selected_cls.predict(X_cls_test[:1]).shape
single_reg_shape = selected_reg.predict(X_reg_test[:1]).shape
assert single_cls_shape == (1,) and single_reg_shape == (1,)
try:
    selected_cls.predict(np.empty((0, X_cls.shape[1])))
    empty_cls = "Unexpectedly accepted empty batch"
except ValueError as exc:
    empty_cls = f"Correctly rejected empty batch: {str(exc).splitlines()[0]}"
checks = {}
for key, sample in [
    ("empty_delivery_input", []),
    ("negative_delivery_input", [[-1.0, 2.0]]),
    ("malformed_delivery_input", [[1.0]]),
    ("nonfinite_delivery_input", [[float("nan"), 2.0]]),
]:
    try:
        validate_delivery_inputs(sample)
        checks[key] = "Unexpectedly accepted invalid input"
    except ValueError as exc:
        checks[key] = f"Correctly rejected: {exc}"
zero_pred = selected_reg.predict(validate_delivery_inputs([[0.0, 0.0]]))
duplicate_pred = selected_reg.predict(validate_delivery_inputs([[5.0, 1.5], [5.0, 1.5]]))
assert zero_pred.shape == (1,) and duplicate_pred.shape == (2,)
assert np.isclose(duplicate_pred[0], duplicate_pred[1])
checks.update({
    "classification_prediction_shape": list(cls_test_pred.shape),
    "regression_prediction_shape": list(reg_test_pred.shape),
    "single_classification_prediction_shape": list(single_cls_shape),
    "single_regression_prediction_shape": list(single_reg_shape),
    "empty_classification_batch": empty_cls,
    "zero_delivery_input": {"accepted": True, "prediction_minutes": float(zero_pred[0])},
    "duplicate_delivery_rows": {"accepted": True, "same_prediction": True},
})
summary = {
    "classification": {
        "dataset": "scikit-learn built-in Wine dataset", "features": int(X_cls.shape[1]),
        "classes": wine.target_names.tolist(), "development_rows": int(len(y_cls_dev)),
        "heldout_rows": int(len(y_cls_test)),
        "selected_model_by_5_fold_development_macro_f1": selected_cls_name,
        "heldout_accuracy": float(cls_test_accuracy), "heldout_macro_f1": float(cls_test_f1)},
    "synthetic_regression": {
        "dataset": "20 self-created fictional store-delivery examples",
        "features": ["distance_km", "weight_kg"], "target": "delivery_minutes",
        "development_rows": int(len(y_reg_dev)), "heldout_rows": int(len(y_reg_test)),
        "selected_model_by_5_fold_development_mae": selected_reg_name,
        "heldout_mae_minutes": float(reg_test_mae)},
    "diabetes_benchmark": {"dataset": "scikit-learn built-in Diabetes teaching dataset",
        "development_rows": int(len(y_dia_dev)), "heldout_rows": int(len(y_dia_test)),
        "validation_results_file": "diabetes_validation_results.csv"},
    "checks": checks,
    "limitations": [
        "Wine and Diabetes are small teaching datasets, not evidence of real deployment performance.",
        "The synthetic delivery dataset has only 20 fictional rows.",
        "A single held-out split gives one estimate; results may vary with different data or splits.",
        "Model selection uses development-set cross-validation; held-out data is not used for selection."
    ],
}
(OUT / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
with (OUT / "independent_practical_output.txt").open("w", encoding="utf-8") as f:
    f.write("WINE VALIDATION RESULTS\n" + cls_results.to_string(index=False) + "\n")
    f.write(f"Selected classifier: {selected_cls_name}\nHeld-out accuracy: {cls_test_accuracy:.4f}; macro F1: {cls_test_f1:.4f}\n")
    f.write("\nSYNTHETIC REGRESSION VALIDATION RESULTS\n" + reg_results.to_string(index=False) + "\n")
    f.write(f"Selected regressor: {selected_reg_name}\nHeld-out MAE: {reg_test_mae:.3f} minutes\n")
    f.write("\nDIABETES VALIDATION RESULTS\n")
    f.write(pd.read_csv(OUT / "diabetes_validation_results.csv").to_string(index=False) + "\n")
    f.write("\nCHECKS\n" + json.dumps(checks, indent=2) + "\n")
    f.write("\nWine classification report:\n" + cls_report)
print((OUT / "independent_practical_output.txt").read_text(encoding="utf-8"))
