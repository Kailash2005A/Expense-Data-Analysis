import unittest
import pandas as pd
from main import clean_expenses

COLUMNS = ["Date", "Category", "Description", "Amount", "Payment_Mode"]

class TestCleaning(unittest.TestCase):
    def test_duplicates_and_missing_values(self):
        data = pd.DataFrame([
            ["2026-01-01", "Food", "Lunch", 100, "UPI"],
            ["2026-01-02", None, "Dinner", None, "UPI"],
            ["2026-01-01", "Food", "Lunch", 100, "UPI"],
        ], columns=COLUMNS)
        result = clean_expenses(data)
        self.assertEqual(len(result), 2)
        self.assertFalse(result.isna().any().any())
        self.assertFalse(result.duplicated().any())

    def test_zero_amount_is_valid(self):
        data = pd.DataFrame([
            ["2026-01-01", "Food", "Tea", 0, "Cash"],
            ["2026-01-02", "Travel", "Bus", 100, "Cash"],
        ], columns=COLUMNS)
        self.assertEqual(clean_expenses(data).loc[0, "Amount"], 0.0)

    def test_non_numeric_amount_is_imputed(self):
        data = pd.DataFrame([
            ["2026-01-01", "Food", "Tea", "bad", "Cash"],
            ["2026-01-02", "Travel", "Bus", 100, "Cash"],
        ], columns=COLUMNS)
        self.assertEqual(clean_expenses(data).loc[0, "Amount"], 100.0)

    def test_invalid_date_is_removed(self):
        data = pd.DataFrame([
            ["bad", "Food", "Tea", 50, "Cash"],
            ["2026-01-02", "Travel", "Bus", 100, "Cash"],
        ], columns=COLUMNS)
        self.assertEqual(len(clean_expenses(data)), 1)

    def test_empty_dataset_raises_error(self):
        with self.assertRaisesRegex(ValueError, "dataset is empty"):
            clean_expenses(pd.DataFrame(columns=COLUMNS))

    def test_missing_column_raises_error(self):
        data = pd.DataFrame(columns=["Date", "Category", "Description", "Payment_Mode"])
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            clean_expenses(data)

if __name__ == "__main__":
    unittest.main()
