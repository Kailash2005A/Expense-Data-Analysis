"""Guided practice examples transcribed from the supplied Sheet 3 screenshots."""
import numpy as np

# 2.1 Weighted score
x = np.array([2, 5, 1])
w = np.array([3, 0.5, -2])
b = 4
print('2.1 Weighted score:', np.dot(x, w) + b)
x_changed = np.array([2, 5, 3])
print('2.1 Changed third feature:', np.dot(x_changed, w) + b)

# 2.2 Matrix product
A = np.array([[1, 2], [0, 3]])
B = np.array([[4, 1], [2, 5]])
print('2.2 AB:', A @ B)
print('2.2 BA:', B @ A)

# 2.3 Conditional probability
requests, mobile, mobile_and_failed = 80, 20, 8
print('2.3 P(mobile and failed):', mobile_and_failed / requests)
print('2.3 P(failed given mobile):', mobile_and_failed / mobile)
print('2.3 After 12 more mobile successes:', mobile_and_failed / (mobile + 12))

# 2.4 Sampling and inference
response_times = np.array([100, 110, 120, 130, 140])
print('2.4 Original mean (ms):', response_times.mean())
with_peak = np.append(response_times, 300)
print('2.4 Mean after adding peak-hour 300 ms:', with_peak.mean())

# 2.5 Measure spread by hand
values = np.array([3, 3, 9, 9], dtype=float)
print('2.5 Mean:', values.mean())
print('2.5 Population variance:', values.var(ddof=0))
print('2.5 Sample variance:', values.var(ddof=1))
print('2.5 Population SD:', values.std(ddof=0))
shifted = values + 10
print('2.5 Mean after adding 10:', shifted.mean(), 'variance:', shifted.var(ddof=0))

# 2.6 Nonlinear association
x = np.array([-2, -1, 0, 1, 2], dtype=float)
y = np.array([4, 1, 0, 1, 4], dtype=float)
print('2.6 Pearson correlation:', np.corrcoef(x, y)[0, 1])
