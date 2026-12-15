"""Guided practices 2.1–2.8 transcribed from the supplied Sheet 3 screenshots."""
import numpy as np

# 2.1 Compute a weighted score
# Input: x=[2,5,1], w=[3,0.5,-2], b=4.
# Procedure: multiply corresponding entries, sum, and add bias.
x = np.array([2, 5, 1])
weights = np.array([3, 0.5, -2])
bias = 4
print('2.1 Weighted score:', np.dot(x, weights) + bias)
# Change one condition: set the third feature to 3.
x_changed = np.array([2, 5, 3])
print('2.1 Changed third feature:', np.dot(x_changed, weights) + bias)

# 2.2 Check a matrix product
A = np.array([[1, 2], [0, 3]])
B = np.array([[4, 1], [2, 5]])
print('2.2 AB:', A @ B)
print('2.2 BA:', B @ A)

# 2.3 Conditional probability from a table
# Input: 80 requests; 20 mobile; 8 both mobile and failed.
requests, mobile, mobile_and_failed = 80, 20, 8
print('2.3 P(mobile and failed):', mobile_and_failed / requests)
print('2.3 P(failed given mobile):', mobile_and_failed / mobile)
# Change: 12 more mobile requests succeed.
print('2.3 After 12 more mobile successes:', mobile_and_failed / (mobile + 12))

# 2.4 Sampling and inference
# Five response times measured at noon; the sample does not represent all-day traffic.
response_times = np.array([100, 110, 120, 130, 140], dtype=float)
print('2.4 Mean for measured requests (ms):', response_times.mean())
# Change: add one peak-hour response time of 300 ms.
with_peak = np.append(response_times, 300)
print('2.4 Mean after adding peak-hour 300 ms:', with_peak.mean())

# 2.5 Measure spread by hand
values = np.array([3, 3, 9, 9], dtype=float)
print('2.5 Mean:', values.mean())
print('2.5 Population variance:', values.var(ddof=0))
print('2.5 Sample variance:', values.var(ddof=1))
print('2.5 Population SD:', values.std(ddof=0))
# Change: add a constant 10 to every value; variance is unchanged.
shifted = values + 10
print('2.5 Mean after adding 10:', shifted.mean())
print('2.5 Population variance after adding 10:', shifted.var(ddof=0))

# 2.6 Recognize nonlinear association
x = np.array([-2, -1, 0, 1, 2], dtype=float)
y = np.array([4, 1, 0, 1, 4], dtype=float)  # y = x squared
print('2.6 Pearson correlation for y=x^2:', np.corrcoef(x, y)[0, 1])
# Change: replace y by 3x; correlation becomes 1.
linear_y = 3 * x
print('2.6 Pearson correlation for y=3x:', np.corrcoef(x, linear_y)[0, 1])

# 2.7 Approximate a derivative
# f(w)=w cubed at w=2. Compare a forward finite difference with 3w squared.
def f(w):
    return w ** 3

w = 2.0
exact_derivative = 3 * w ** 2
for increment in (0.01, 0.1):
    finite_difference = (f(w + increment) - f(w)) / increment
    print(f'2.7 Finite difference h={increment}:', round(finite_difference, 4))
print('2.7 Exact derivative at w=2:', exact_derivative)

# 2.8 Track loss across updates
# L(w)=w squared; gradient=2w; start w=8; learning rate=0.25.
def track_loss(rate, steps=3):
    parameter = 8.0
    history = []
    for step in range(1, steps + 1):
        gradient = 2 * parameter
        parameter -= rate * gradient
        loss = parameter ** 2
        history.append((step, parameter, loss))
    return history

for step, parameter, loss in track_loss(rate=0.25):
    print(f'2.8 rate=0.25 step={step}: w={parameter:g}, loss={loss:g}')

# Change: use learning rate 1.0; the parameter alternates between -8 and 8.
for step, parameter, loss in track_loss(rate=1.0):
    print(f'2.8 rate=1.0 step={step}: w={parameter:g}, loss={loss:g}')
