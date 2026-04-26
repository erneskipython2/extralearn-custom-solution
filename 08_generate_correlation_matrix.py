# generate_correlation_matrix.py

import pandas as pd
import os
import seaborn as sns
import matplotlib.pyplot as plt

def main():
    """
    Main function to generate a correlation matrix heatmap for the numerical
    and suitably encoded categorical features, and save the results.
    """
    print("--- Correlation Matrix Generation Script Started ---")

    # --- Define Paths and Load Data ---
    data_dir = "data"
    assets_dir = "assets"
    reports_data_dir = os.path.join("reports", "eda_data")

    input_filepath = os.path.join(data_dir, "leads_cleaned.csv")
    
    os.makedirs(assets_dir, exist_ok=True)
    os.makedirs(reports_data_dir, exist_ok=True)

    print(f"\n[INFO] Loading cleaned data from '{input_filepath}'...")
    try:
        df = pd.read_csv(input_filepath).drop(columns=['ID'])
        print("[SUCCESS] Cleaned data loaded successfully.")
    except FileNotFoundError:
        print(f"[ERROR] Cleaned data file not found at '{input_filepath}'.")
        return

    # --- Prepare Data for Correlation ---
    # Create a copy for manipulation
    df_corr = df.copy()

    # Encode categorical variables for the correlation matrix
    # Ordinal mapping for 'profile_completed'
    profile_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
    df_corr['profile_completed'] = df_corr['profile_completed'].map(profile_mapping)

    # Convert all other object columns to numerical codes
    for col in df_corr.select_dtypes(include='object').columns:
        df_corr[col], _ = pd.factorize(df_corr[col])

    print("[INFO] Data encoded for correlation analysis.")
    
    # --- Calculate and Save Correlation Matrix Data ---
    print("[INFO] Calculating correlation matrix...")
    correlation_matrix = df_corr.corr()
    
    data_save_path = os.path.join(reports_data_dir, "data_full_correlation_matrix.csv")
    try:
        correlation_matrix.to_csv(data_save_path)
        print(f"[SUCCESS] Full correlation data saved to '{data_save_path}'")
    except Exception as e:
        print(f"[ERROR] Could not save correlation data. Reason: {e}")

    # --- Generate and Save Heatmap Visualization ---
    print("[INFO] Generating correlation heatmap visualization...")
    plt.figure(figsize=(18, 15))
    sns.set_context("notebook")
    
    heatmap = sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', linewidths=.5)
    heatmap.set_title('Feature Correlation Matrix', fontdict={'fontsize':18}, pad=12)
    
    image_save_path = os.path.join(assets_dir, "correlation_matrix_heatmap.png")
    try:
        plt.tight_layout()
        plt.savefig(image_save_path)
        plt.close()
        print(f"[SUCCESS] Heatmap image saved to '{image_save_path}'")
    except Exception as e:
        print(f"[ERROR] Could not save heatmap image. Reason: {e}")

    # --- Generate and Save Correlation with Target Plot (Bonus!) ---
    # This plot is often more insightful than the full matrix
    print("[INFO] Generating 'Correlation with Target' bar plot...")
    corr_with_target = correlation_matrix['status'].sort_values(ascending=False)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x=corr_with_target.values, y=corr_with_target.index, palette='vlag')
    
    plt.title('Correlation of Features with Conversion Status', fontsize=16, weight='bold')
    plt.xlabel('Correlation Coefficient', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    
    bonus_image_path = os.path.join(assets_dir, "correlation_with_target.png")
    try:
        plt.tight_layout()
        plt.savefig(bonus_image_path)
        plt.close()
        print(f"[SUCCESS] Bonus plot 'Correlation with Target' saved to '{bonus_image_path}'")
    except Exception as e:
        print(f"[ERROR] Could not save bonus plot. Reason: {e}")

    print("\n--- Correlation Matrix Generation Script Finished ---")

if __name__ == "__main__":
    main()

