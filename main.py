from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
COLUMNS = ["Date", "Category", "Description", "Amount", "Payment_Mode"]

def clean_expenses(data):
    if data.empty:
        raise ValueError("The dataset is empty. Add at least one expense record.")
    missing = [c for c in COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    df = data[COLUMNS].copy()
    df = df.replace(r"^\s*$", np.nan, regex=True)
    df = df.replace(["NA", "N/A", "null", "None"], np.nan)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df = df.dropna(subset=["Date"])
    if df.empty:
        raise ValueError("No valid expense records remain after checking dates.")
    for col in ["Category", "Description", "Payment_Mode"]:
        mode = df[col].mode(dropna=True)
        df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")
    median = df["Amount"].median()
    df["Amount"] = df["Amount"].fillna(0.0 if pd.isna(median) else median)
    return df.drop_duplicates().reset_index(drop=True)

def main():
    original = pd.read_csv(BASE / "expenses.csv")
    cleaned = clean_expenses(original)
    cleaned.to_csv(BASE / "clean.csv", index=False)
    totals = cleaned.groupby("Category")["Amount"].sum().sort_values(ascending=False)
    totals.rename("Total_Amount").to_csv(BASE / "category_totals.csv", header=True)
    plt.figure(figsize=(9, 5))
    totals.plot(kind="bar")
    plt.title("Category-wise Expense Analysis")
    plt.xlabel("Expense Category")
    plt.ylabel("Total Expense (Rs.)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(BASE / "expense_chart.png", dpi=150)
    plt.close()
    print(f"Total expense: Rs. {np.sum(cleaned['Amount']):,.2f}")
    print(f"Average expense: Rs. {np.mean(cleaned['Amount']):,.2f}")
    print("\nCategory-wise totals:\n", totals)
    print("\nGenerated clean.csv, category_totals.csv and expense_chart.png")

if __name__ == "__main__":
    main()
