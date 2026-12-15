"""Week 2: Mathematics & Statistics for Machine Learning.

Run:
    pip install -r requirements.txt
    python study_time_stats.py
    python -m unittest discover -s tests -v
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "study_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def calculate_statistics(values):
    """Return descriptive statistics using population and sample conventions."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Input must be a non-empty one-dimensional vector.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input values must all be finite numbers.")
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "population_variance": float(np.var(arr, ddof=0)),
        "sample_variance": float(np.var(arr, ddof=1)) if arr.size > 1 else None,
        "population_std_dev": float(np.std(arr, ddof=0)),
        "sample_std_dev": float(np.std(arr, ddof=1)) if arr.size > 1 else None,
    }

def paired_statistics(hours, marks):
    """Compute dot product, population/sample covariance, and correlation."""
    x = np.asarray(hours, dtype=float)
    y = np.asarray(marks, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size == 0:
        raise ValueError("Paired vectors must be non-empty 1-D arrays of equal length.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Paired vectors must contain only finite values.")
    covariance_population = float(np.cov(x, y, ddof=0)[0, 1])
    covariance_sample = float(np.cov(x, y, ddof=1)[0, 1]) if x.size > 1 else None
    std_product = float(np.std(x) * np.std(y))
    correlation = None if std_product == 0 else float(covariance_population / std_product)
    return {
        "dot_product": float(np.dot(x, y)),
        "population_covariance": covariance_population,
        "sample_covariance": covariance_sample,
        "pearson_correlation": correlation,
    }

def gradient_descent(x, y, learning_rate, iterations=100):
    """Fit y = w*x + b by minimizing MSE on standardized x and y."""
    if learning_rate <= 0 or iterations < 1:
        raise ValueError("Learning rate and iteration count must be positive.")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.ndim != 1 or y.ndim != 1 or x.size == 0:
        raise ValueError("x and y must be non-empty 1-D arrays of equal length.")
    x_std = np.std(x)
    y_std = np.std(y)
    if x_std == 0 or y_std == 0:
        raise ValueError("Gradient descent requires non-constant x and y.")
    xs = (x - np.mean(x)) / x_std
    ys = (y - np.mean(y)) / y_std
    weight = 0.0
    bias = 0.0
    losses = []
    # Record the initial loss, then perform exactly the requested number of updates.
    errors = weight * xs + bias - ys
    losses.append(float(np.mean(errors ** 2)))
    for _ in range(iterations):
        errors = weight * xs + bias - ys
        dw = 2.0 * np.mean(errors * xs)
        db = 2.0 * np.mean(errors)
        weight -= learning_rate * dw
        bias -= learning_rate * db
        errors = weight * xs + bias - ys
        losses.append(float(np.mean(errors ** 2)))
    return {"learning_rate": learning_rate, "iterations": iterations,
            "final_loss": losses[-1], "weight": float(weight),
            "bias": float(bias), "losses": losses}

def main():
    data = pd.read_csv(DATA_PATH)
    required = {"study_hours", "quiz_marks"}
    if not required.issubset(data.columns):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")
    hours = data["study_hours"].to_numpy(dtype=float)
    marks = data["quiz_marks"].to_numpy(dtype=float)

    hour_stats = calculate_statistics(hours)
    mark_stats = calculate_statistics(marks)
    paired = paired_statistics(hours, marks)

    outlier_hours = hours.copy()
    outlier_hours[-1] = 25.0
    outlier_stats = calculate_statistics(outlier_hours)

    constant_hours = np.full(8, 5.0)
    constant_stats = calculate_statistics(constant_hours)
    constant_pair = paired_statistics(constant_hours, marks)

    gd_results = [
        gradient_descent(hours, marks, learning_rate=0.01, iterations=100),
        gradient_descent(hours, marks, learning_rate=0.1, iterations=100),
    ]

    rows = []
    for label, stats in [("study_hours", hour_stats), ("quiz_marks", mark_stats),
                         ("study_hours_with_outlier_25", outlier_stats),
                         ("constant_hours_5", constant_stats)]:
        rows.append({"dataset": label, **stats})
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "statistics_summary.csv", index=False)

    pd.DataFrame([{
        "dot_product": paired["dot_product"],
        "population_covariance": paired["population_covariance"],
        "sample_covariance": paired["sample_covariance"],
        "pearson_correlation": paired["pearson_correlation"],
        "constant_vector_correlation": constant_pair["pearson_correlation"],
    }]).to_csv(OUTPUT_DIR / "paired_statistics.csv", index=False)

    loss_rows = []
    for result in gd_results:
        for iteration, loss in enumerate(result["losses"]):
            loss_rows.append({"learning_rate": result["learning_rate"],
                              "iteration": iteration, "loss": loss})
    pd.DataFrame(loss_rows).to_csv(OUTPUT_DIR / "gradient_descent_losses.csv", index=False)

    plt.figure(figsize=(8, 5))
    for result in gd_results:
        plt.plot(range(len(result["losses"])), result["losses"],
                 label=f"Learning rate = {result['learning_rate']}")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error (standardized data)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_curve.png", dpi=160)
    plt.savefig(OUTPUT_DIR / "loss_curve.svg")
    plt.close()

    print("WEEK 2 - STUDY-TIME STATISTICS")
    print("Study hours:", hour_stats)
    print("Quiz marks:", mark_stats)
    print("Paired statistics:", paired)
    print("Outlier (5.0 replaced with 25.0):", outlier_stats)
    print("Constant vector:", constant_stats)
    print("Constant-vector correlation:", constant_pair["pearson_correlation"])
    for result in gd_results:
        print(f"Gradient descent lr={result['learning_rate']}: "
              f"initial_loss={result['losses'][0]:.6f}, "
              f"loss_after_100={result['final_loss']:.6f}")
    print(f"Saved outputs in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
