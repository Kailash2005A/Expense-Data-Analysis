# Week 2 – Mathematics & Statistics for Machine Learning: Study-time Statistics

## Assignment coverage
- Eight daily study-hour values and paired quiz marks.
- Mean, median, population/sample variance and standard deviation.
- Dot product, population/sample covariance and Pearson correlation.
- Outlier experiment: replace the last study-hour value (5.0) with 25.0.
- Constant-vector boundary case: eight values of 5.0; zero spread, with correlation reported as undefined.
- Gradient descent using learning rates 0.01 and 0.1; compare MSE loss over exactly 100 parameter updates.
- Loss-versus-iteration plot, generated CSV outputs and automated tests.
- Separate `walkthrough/` folder now contains the visible Sheet 3 code examples and guided-practice exercises transcribed from the screenshots supplied.

## Data provenance
The eight paired observations are the sample values explicitly printed in the Week 2 task screenshot. They are illustrative, self-created synthetic sample data, not collected personal records.

## Sheet 3 walkthrough
The separate `walkthrough/` folder reproduces the code and guided-practice sections visible in the supplied Sheet 3 screenshots. It includes the NumPy lesson, statistics workshop, one-weight gradient descent example and guided practices 2.1–2.8. Only visible captured sections are transcribed.

## Requirements
- Python 3.9+
- numpy
- pandas
- matplotlib

From the repository root, run:

```bash
cd week-02
pip install -r requirements.txt
python study_time_stats.py
python -m unittest discover -s tests -v
```

The analysis script writes generated CSV files and both `outputs/loss_curve.png` and `outputs/loss_curve.svg`.

## Results (population variance uses ddof=0)
Study hours `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`:
- Mean = 2.8125
- Median = 2.75
- Population variance = 1.55859375
- Sample variance = 1.78125
- Population standard deviation = 1.24843652
- Sample standard deviation = 1.33463478

Quiz marks `[42, 48, 55, 62, 68, 74, 81, 88]`:
- Mean = 64.75
- Median = 65
- Population variance = 225.1875
- Sample variance = 257.35714286
- Population standard deviation = 15.00624870
- Sample standard deviation = 16.04235465

Paired calculations:
- Dot product = 1606
- Population covariance = 18.640625
- Sample covariance = 21.30357143
- Pearson correlation = 0.99499721

Gradient descent standardizes both vectors, fits `prediction = weight * x + bias`, and minimizes mean squared error. After 100 updates:
- Learning rate 0.01: loss = 0.02739295
- Learning rate 0.1: loss = 0.00998054

For this setup, 0.1 converges faster; a larger learning rate is not always better.

## Observations and limitations
- Replacing 5.0 with 25.0 increases the mean from 2.8125 to 5.3125 and population variance from 1.5586 to 56.2461; the median remains 2.75. If these represent daily hours, 25 hours is impossible within a 24-hour day and should be investigated as a possible data-entry or unit error. Do not automatically delete it; 25 may be plausible if the unit is weekly hours.
- A constant vector has zero spread. Correlation with it is undefined because its standard deviation is zero; the program returns `None` instead of dividing by zero.
- Correlation describes association, not causation. This small synthetic sample does not prove that study hours cause higher quiz marks.
- Results depend on the selected sample and the stated variance convention.
