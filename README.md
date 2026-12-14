# Expense Data Cleaning & Exploratory Analysis

## Project Description
This project performs data cleaning and exploratory data analysis on a fictional expense dataset using Python, Pandas, NumPy and Matplotlib.

## Dataset
The original dataset contains 16 records, including missing values and an intentional duplicate row.

## Technologies
- Python
- Pandas
- NumPy
- Matplotlib

## Data Cleaning
1. Identify missing values.
2. Convert expense amounts to numeric values.
3. Fill missing category, description and payment mode values using the mode.
4. Fill missing amounts using the median.
5. Remove invalid dates and duplicate rows.

## Analysis
- Total expenses: Rs. 12,849.00
- Average expense: Rs. 856.60
- Category-wise expense totals
- Labelled bar chart

## Run
Install dependencies with `pip install -r requirements.txt`.
Run `python main.py`.
Run tests with `python -m unittest -v test_project.py`.

## Limitations
The dataset is fictional. Median and mode imputation can affect the distribution of the data. Running main.py generates the Matplotlib PNG chart.
