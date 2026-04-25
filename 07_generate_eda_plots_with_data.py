# generate_eda_plots_with_data.py

import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt

def generate_occupation_plot(df, image_save_path, data_save_path):
    """
    Generates and saves a bar chart for conversion rate by occupation,
    and exports the underlying data to a CSV.
    """
    print("[INFO] Generating 'Conversion Rate by Occupation' plot and data...")
    plt.figure(figsize=(10, 6))
    
    # Calculate conversion rate and save the data
    occupation_data = df.groupby('current_occupation')['status'].value_counts(normalize=True).unstack() * 100
    occupation_data.rename(columns={0: 'rate_not_converted', 1: 'rate_converted'}, inplace=True)
    occupation_data.to_csv(data_save_path)
    
    # Prepare data for plotting (only the conversion rate)
    plot_data = occupation_data['rate_converted'].sort_values(ascending=False)
    
    ax = sns.barplot(x=plot_data.index, y=plot_data.values, palette='viridis')
    
    ax.set_title('Conversion Rate by Occupation', fontsize=16, weight='bold')
    ax.set_xlabel('Occupation', fontsize=12)
    ax.set_ylabel('Conversion Rate (%)', fontsize=12)
    
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.1f}%', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 9), textcoords='offset points', weight='bold')
        
    plt.tight_layout()
    plt.savefig(image_save_path)
    plt.close()
    print(f"[SUCCESS] Plot saved to '{image_save_path}' and data to '{data_save_path}'")

def generate_time_spent_plot(df, image_save_path, data_save_path):
    """
    Generates a box plot for time spent on website and exports summary statistics to a CSV.
    """
    print("[INFO] Generating 'Time Spent on Website' plot and data...")
    plt.figure(figsize=(10, 7))
    
    # Calculate summary statistics and save the data
    time_data = df.groupby('status')['time_spent_on_website'].describe()
    time_data.to_csv(data_save_path)
    
    sns.boxplot(x='status', y='time_spent_on_website', data=df, palette='pastel')
    
    plt.title('Time Spent on Website by Conversion Status', fontsize=16, weight='bold')
    plt.xlabel('Conversion Status (0 = Not Converted, 1 = Converted)', fontsize=12)
    plt.ylabel('Time Spent on Website (seconds)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(image_save_path)
    plt.close()
    print(f"[SUCCESS] Plot saved to '{image_save_path}' and data to '{data_save_path}'")

def generate_profile_completed_plot(df, image_save_path, data_save_path):
    """
    Generates a stacked percentage bar chart for profile completion and exports the data to a CSV.
    """
    print("[INFO] Generating 'Profile Completion' plot and data...")
    
    # Calculate contingency table and save the data
    contingency_data = pd.crosstab(df['profile_completed'], df['status'], normalize='index') * 100
    contingency_data = contingency_data.reindex(['Low', 'Medium', 'High'])
    contingency_data.to_csv(data_save_path)
    
    ax = contingency_data.plot(kind='bar', stacked=True, figsize=(12, 7), 
                                colormap='coolwarm', rot=0)

    plt.title('Distribution of Conversion Status by Profile Completion', fontsize=16, weight='bold')
    plt.xlabel('Profile Completion Level', fontsize=12)
    plt.ylabel('Percentage of Leads (%)', fontsize=12)
    plt.legend(title='Status', labels=['Not Converted (0)', 'Converted (1)'])
    
    for c in ax.containers:
        ax.bar_label(c, label_type='center', fmt='%.1f%%', color='white', weight='bold')
        
    plt.tight_layout()
    plt.savefig(image_save_path)
    plt.close()
    print(f"[SUCCESS] Plot saved to '{image_save_path}' and data to '{data_save_path}'")

def main():
    """
    Main function to orchestrate the generation of all EDA plots and their data.
    """
    print("--- EDA Plot & Data Generation Script Started ---")

    # --- Define Paths ---
    data_dir = "data"
    assets_dir = "assets"
    reports_data_dir = os.path.join("reports", "eda_data")
    
    input_filepath = os.path.join(data_dir, "leads_cleaned.csv")
    
    os.makedirs(assets_dir, exist_ok=True)
    os.makedirs(reports_data_dir, exist_ok=True)
    print(f"[INFO] Assets will be saved in '{assets_dir}/'")
    print(f"[INFO] Data for plots will be saved in '{reports_data_dir}/'")

    # --- Load Data ---
    print(f"\n[INFO] Loading cleaned data from '{input_filepath}'...")
    try:
        df = pd.read_csv(input_filepath)
        print("[SUCCESS] Cleaned data loaded successfully.")
    except FileNotFoundError:
        print(f"[ERROR] Cleaned data file not found.")
        return

    # --- Set Plotting Style ---
    sns.set_style("whitegrid")
    sns.set_context("talk")

    # --- Generate and Save Each Plot and its Data ---
    generate_occupation_plot(df, 
                             os.path.join(assets_dir, "conversion_by_occupation.png"),
                             os.path.join(reports_data_dir, "data_conversion_by_occupation.csv"))
                             
    generate_time_spent_plot(df, 
                             os.path.join(assets_dir, "time_spent_by_status.png"),
                             os.path.join(reports_data_dir, "data_time_spent_by_status.csv"))
                             
    generate_profile_completed_plot(df, 
                                    os.path.join(assets_dir, "profile_completion_by_status.png"),
                                    os.path.join(reports_data_dir, "data_profile_completion_by_status.csv"))

    print("\n--- EDA Plot & Data Generation Script Finished ---")

if __name__ == "__main__":
    main()
