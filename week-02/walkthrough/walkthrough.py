"""Reproduce the visible Week 2 sample-input walkthrough.

Run from week-02:
    python walkthrough/walkthrough.py

This uses the sample pair printed in the Week 2 assignment screenshot.
It is not claimed to be an exact copy of Sheet 3, which was not supplied.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study_time_stats import calculate_statistics, paired_statistics, gradient_descent

study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]

print("STUDY HOURS:", calculate_statistics(study_hours))
print("QUIZ MARKS:", calculate_statistics(quiz_marks))
print("PAIRED STATISTICS:", paired_statistics(study_hours, quiz_marks))

outlier_hours = study_hours.copy()
outlier_hours[-1] = 25.0
print("OUTLIER TEST (5.0 -> 25.0):", calculate_statistics(outlier_hours))

constant_hours = [5.0] * 8
print("CONSTANT VECTOR:", calculate_statistics(constant_hours))
print("CONSTANT VECTOR CORRELATION:", paired_statistics(constant_hours, quiz_marks)["pearson_correlation"])

for rate in (0.01, 0.1):
    result = gradient_descent(study_hours, quiz_marks, rate, iterations=100)
    print(f"GRADIENT DESCENT lr={rate}: initial_loss={result['losses'][0]:.8f}, final_loss={result['final_loss']:.8f}")
