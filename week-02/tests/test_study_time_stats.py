import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_time_stats import calculate_statistics, paired_statistics, gradient_descent

class TestStudyTimeStatistics(unittest.TestCase):
    def setUp(self):
        self.hours=np.array([1.0,1.5,2.0,2.5,3.0,3.5,4.0,5.0])
        self.marks=np.array([42,48,55,62,68,74,81,88])
    def test_mean_median(self):
        r=calculate_statistics(self.hours); self.assertAlmostEqual(r['mean'],2.8125); self.assertAlmostEqual(r['median'],2.75)
    def test_population_sample_variance(self):
        r=calculate_statistics(self.hours); self.assertAlmostEqual(r['population_variance'],1.55859375); self.assertAlmostEqual(r['sample_variance'],1.78125)
    def test_dot_product(self): self.assertAlmostEqual(paired_statistics(self.hours,self.marks)['dot_product'],1606.0)
    def test_correlation(self):
        c=paired_statistics(self.hours,self.marks)['pearson_correlation']; self.assertGreater(c,.99); self.assertLessEqual(abs(c),1)
    def test_outlier(self):
        a=calculate_statistics(self.hours); x=self.hours.copy(); x[-1]=25; b=calculate_statistics(x)
        self.assertEqual(a['median'],b['median']); self.assertGreater(b['mean'],a['mean']); self.assertGreater(b['population_variance'],a['population_variance'])
    def test_constant_vector(self):
        x=np.full(8,5.); r=calculate_statistics(x); self.assertEqual(r['population_variance'],0); self.assertEqual(r['population_std_dev'],0); self.assertIsNone(paired_statistics(x,self.marks)['pearson_correlation'])
    def test_gradient_descent_rates(self):
        a=gradient_descent(self.hours,self.marks,.01,100); b=gradient_descent(self.hours,self.marks,.1,100); self.assertLess(b['final_loss'],a['final_loss'])
    def test_empty(self):
        with self.assertRaises(ValueError): calculate_statistics([])
    def test_mismatched_vectors(self):
        with self.assertRaises(ValueError): paired_statistics([1,2],[3])

if __name__=='__main__': unittest.main()
