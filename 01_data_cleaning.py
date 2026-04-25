# 01_data_cleaning.py
# pip install numpy==2.0.2 pandas==2.2.2 scikit-learn==1.6.1 matplotlib==3.10.0 seaborn==0.13.2 joblib==1.4.2
# 01_data_cleaning_with_reports.py

import pandas as pd
import numpy as np
import os
import io

def main():
    """
    Main function to load, explore, clean, and save the lead data.
    This version saves the exploratory analysis results to files.
    """
    print("--- Stage 1 (v2): Data Cleaning & Reporting Started ---")

    # Define paths
    data_dir = "data"
    reports_dir = "reports"
    input_filepath = os.path.join(data_dir, "leads.csv")
    output_filepath = os.path.join(data_dir, "leads_cleaned.csv")

    # --- Create Directories if they don't exist ---
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    print(f"[INFO] Directories '{data_dir}/' and '{reports_dir}/' are ready.")

    # --- Data Loading ---
    print(f"\n[INFO] Loading data from '{input_filepath}'...")
    try:
        data = pd.read_csv(input_filepath)
        print("[SUCCESS] Data loaded successfully.")
    except FileNotFoundError:
        print(f"[ERROR] File not found at '{input_filepath}'.")
        print("[INFO] Please make sure 'leads.csv' is in a 'data' directory.")
        return

    df = data.copy()

    # --- Data Exploration & Saving Reports ---
    print("\n--- Generating Data Exploration Reports ---")

    # 1. Shape of the dataset
    initial_shape = df.shape
    print(f"[INFO] Initial dataset shape: {initial_shape[0]} rows and {initial_shape[1]} columns.")

    # 2. Data types and non-null counts
    try:
        with open(os.path.join(reports_dir, "01_data_types_and_nulls.txt"), "w") as f:
            f.write("Data Types and Non-Null Counts:\n\n")
            buffer = io.StringIO()
            df.info(buf=buffer)
            f.write(buffer.getvalue())
        print(f"[SUCCESS] Report '01_data_types_and_nulls.txt' saved.")
    except Exception as e:
        print(f"[ERROR] Could not save data types report. Reason: {e}")

    # 3. Statistical summary
    try:
        statistical_summary = df.describe().T
        summary_path = os.path.join(reports_dir, "01_statistical_summary.csv")
        statistical_summary.to_csv(summary_path)
        print(f"[SUCCESS] Report '01_statistical_summary.csv' saved.")
    except Exception as e:
        print(f"[ERROR] Could not save statistical summary. Reason: {e}")

    # 4. Number of unique values
    try:
        unique_values = df.nunique().reset_index()
        unique_values.columns = ['column', 'unique_count']
        unique_path = os.path.join(reports_dir, "01_unique_values_count.csv")
        unique_values.to_csv(unique_path, index=False)
        print(f"[SUCCESS] Report '01_unique_values_count.csv' saved.")
    except Exception as e:
        print(f"[ERROR] Could not save unique values report. Reason: {e}")

    # --- Data Cleaning (Handling Duplicates) ---
    print("\n--- Data Cleaning ---")
    
    num_duplicates = df.duplicated().sum()
    print(f"\n[INFO] Number of duplicate rows found: {num_duplicates}")

    if num_duplicates > 0:
        df.drop_duplicates(inplace=True)
        print(f"[SUCCESS] {num_duplicates} duplicate rows have been removed.")
        print(f"[INFO] Shape after dropping duplicates: {df.shape[0]} rows and {df.shape[1]} columns.")
    else:
        print("[INFO] No duplicate rows to remove.")

    # 5. Cleaning summary report
    try:
        with open(os.path.join(reports_dir, "01_cleaning_summary.txt"), "w") as f:
            f.write("Data Cleaning Summary:\n\n")
            f.write(f"Initial number of rows: {initial_shape[0]}\n")
            f.write(f"Number of duplicate rows found: {num_duplicates}\n")
            f.write(f"Number of duplicate rows removed: {num_duplicates}\n")
            f.write(f"Final number of rows: {df.shape[0]}\n")
        print(f"[SUCCESS] Report '01_cleaning_summary.txt' saved.")
    except Exception as e:
        print(f"[ERROR] Could not save cleaning summary. Reason: {e}")

    # --- Saving the Cleaned Data ---
    print(f"\n[INFO] Saving the cleaned data to '{output_filepath}'...")
    try:
        df.to_csv(output_filepath, index=False)
        print(f"[SUCCESS] Cleaned data saved successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to save the file. Reason: {e}")
        return

    print("\n--- Stage 1 (v2): Data Cleaning & Reporting Finished ---")

if __name__ == "__main__":
    main()

