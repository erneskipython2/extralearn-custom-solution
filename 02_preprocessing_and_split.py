# 02_preprocessing_and_split.py

import pandas as pd
import numpy as np
import os

def main():
    """
    Main function to preprocess the data (outlier treatment) and
    split it into training and testing sets for modeling.
    """
    print("--- Stage 2: Data Preprocessing & Splitting Started ---")

    # --- Define Paths and Load Data ---
    data_dir = "data"
    reports_dir = "reports"
    input_filepath = os.path.join(data_dir, "leads_cleaned.csv")

    os.makedirs(reports_dir, exist_ok=True)

    print(f"\n[INFO] Loading cleaned data from '{input_filepath}'...")
    try:
        df = pd.read_csv(input_filepath)
        print("[SUCCESS] Cleaned data loaded successfully.")
    except FileNotFoundError:
        print(f"[ERROR] Cleaned data file not found at '{input_filepath}'.")
        print("[INFO] Please run the script '01_data_cleaning_with_reports.py' first.")
        return

    # --- Outlier Treatment (Capping at 99th Percentile) ---
    print("\n--- Applying Outlier Treatment ---")
    
    # Identify numerical columns for treatment based on the notebook's EDA
    numerical_cols = ['age', 'website_visits', 'time_spent_on_website', 'page_views_per_visit']
    outlier_report_data = []

    for col in numerical_cols:
        # Calculate the 99th percentile
        percentile_99 = df[col].quantile(0.99)
        
        # Cap the outliers
        df[col] = np.where(df[col] > percentile_99, percentile_99, df[col])
        
        # Store report data
        outlier_report_data.append({'column': col, 'capping_value_99th_percentile': percentile_99})
        print(f"[INFO] Capped outliers in '{col}' at value {percentile_99:.2f}")

    # Save the outlier treatment report
    try:
        outlier_report_df = pd.DataFrame(outlier_report_data)
        report_path = os.path.join(reports_dir, "02_outlier_treatment_summary.csv")
        outlier_report_df.to_csv(report_path, index=False)
        print(f"[SUCCESS] Report '02_outlier_treatment_summary.csv' saved.")
    except Exception as e:
        print(f"[ERROR] Could not save outlier treatment report. Reason: {e}")

    # --- Feature (X) and Target (y) Split ---
    print("\n--- Separating Features (X) and Target (y) ---")
    
    # The notebook drops 'ID' and 'status' from features
    X = df.drop(columns=['ID', 'status'])
    y = df['status']
    
    print(f"[INFO] Shape of features (X): {X.shape}")
    print(f"[INFO] Shape of target (y): {y.shape}")

    # --- Train-Test Split ---
    from sklearn.model_selection import train_test_split
    
    # Replicating the split from the notebook for reproducibility
    # test_size=0.3, random_state=1, stratify=y
    print("\n--- Splitting Data into Training and Testing Sets ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=1, stratify=y
    )
    
    print(f"[INFO] Shape of X_train: {X_train.shape}")
    print(f"[INFO] Shape of X_test: {X_test.shape}")
    print(f"[INFO] Shape of y_train: {y_train.shape}")
    print(f"[INFO] Shape of y_test: {y_test.shape}")

    # --- Saving the Split Data ---
    print("\n--- Saving Data Splits to CSV Files ---")
    try:
        X_train.to_csv(os.path.join(data_dir, "X_train.csv"), index=False)
        X_test.to_csv(os.path.join(data_dir, "X_test.csv"), index=False)
        y_train.to_csv(os.path.join(data_dir, "y_train.csv"), index=False)
        y_test.to_csv(os.path.join(data_dir, "y_test.csv"), index=False)
        print(f"[SUCCESS] All data splits saved successfully in '{data_dir}/'.")
    except Exception as e:
        print(f"[ERROR] Failed to save data splits. Reason: {e}")

    print("\n--- Stage 2: Data Preprocessing & Splitting Finished ---")

if __name__ == "__main__":
    main()

