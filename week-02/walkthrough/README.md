# Sheet 3 – Hands-On Code Walkthrough (Week 2)

This folder reproduces the code and guided-practice inputs visible in the supplied Sheet 3 screenshots. It is separate from the independent eight-day study-time task.

## Run
From the `week-02` folder:

```bash
python -m pip install -r requirements.txt
python walkthrough/lesson.py
python walkthrough/statistics_workshop.py
python walkthrough/learn_one_weight.py
python walkthrough/guided_practice.py
```

## Files
- `lesson.py`: NumPy array mean/variance, dot product, correlation, and the five-step weight update loop.
- `statistics_workshop.py`: supplied hours/scores arrays, population and sample variance, covariance, correlation, and outlier replacement.
- `learn_one_weight.py`: supplied three-point linear example, MSE gradient, learning rate 0.05, and 12 updates.
- `guided_practice.py`: guided practices 2.1–2.8, including sampling, spread, nonlinear association, finite-difference derivative approximation, and loss updates.
- `observed_output.txt`: expected output for the transcribed examples and guided practices.

## Newly supplied missing sections
- **2.4 Sampling and inference:** five noon response times have mean 120 ms; adding one 300 ms peak-hour response produces mean 150 ms. The noon-only sample cannot establish all-day latency.
- **2.5 Measure spread by hand:** for [3,3,9,9], mean=6, population variance=9, sample variance=12, and population SD=3. Adding 10 shifts the mean to 16 without changing variance.
- **2.6 Recognize nonlinear association:** x=[-2,-1,0,1,2], y=[4,1,0,1,4] has Pearson correlation 0 despite y=x². Replacing y with 3x gives correlation 1.
- **2.7 Approximate a derivative:** for f(w)=w³ at w=2, the forward difference with increment 0.01 is 12.0601, compared with exact derivative 12. With increment 0.1 it is 12.61.
- **2.8 Track loss across updates:** for L(w)=w², start w=8 and rate 0.25 gives successive w values 4,2,1 and losses 16,4,1. Rate 1.0 alternates w between -8 and 8 while loss remains 64.

Only visible captured content is transcribed; material outside the supplied screenshots is not claimed to be included.
