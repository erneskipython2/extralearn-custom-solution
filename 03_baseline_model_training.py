# 03_baseline_model_training.py

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier

def main():
    """
    Main function to define the preprocessing pipeline, build a baseline
    Decision Tree model, and evaluate it using cross-validation.
    """
    print("--- Stage 3: Baseline Model Training & Evaluation Started ---")

    # --- Define Paths and Load Data ---
    data_dir = "data"
    reports_dir = "reports"
    
    X_train_path = os.path.join(data_dir, "X_train.csv")
    y_train_path = os.path.join(data_dir, "y_train.csv")
    
    os.makedirs(reports_dir, exist_ok=True)

    print("\n[INFO] Loading training data...")
    try:
        X_train = pd.read_csv(X_train_path)
        y_train = pd.read_csv(y_train_path).squeeze() # Use .squeeze() to convert DataFrame to Series
        print("[SUCCESS] Training data loaded successfully.")
    except FileNotFoundError as e:
        print(f"[ERROR] Training data file not found. Details: {e}")
        print("[INFO] Please run the previous stages first.")
        return

    # --- Define Preprocessing Pipeline ---
    # Based on the notebook's feature separation
    categorical_features = ['current_occupation', 'first_interaction', 'profile_completed', 'last_activity']
    numerical_features = X_train.select_dtypes(include=np.number).columns.tolist()

    print("\n--- Defining Preprocessing Steps ---")
    
    # Create the preprocessing pipelines for both numeric and categorical data
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ], 
        remainder='passthrough' # Keep other columns if any
    )
    print("[INFO] Preprocessing pipeline defined successfully.")

    # --- Define and Evaluate Baseline Model ---
    print("\n--- Building and Evaluating Baseline Decision Tree Model ---")

    # Define the model with a fixed random_state for reproducibility
    baseline_model = DecisionTreeClassifier(random_state=1)

    # Create the full pipeline by combining the preprocessor and the model
    full_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', baseline_model)
    ])
    
    # --- Evaluate using Cross-Validation ---
    # The business goal is to identify as many potential customers as possible,
    # so 'recall' is the chosen metric.
    print("[INFO] Evaluating model using 5-fold cross-validation...")
    # We use scoring='recall' for the positive class (status=1)
    cv_scores = cross_val_score(full_pipeline, X_train, y_train, cv=5, scoring='recall')
    
    mean_recall = np.mean(cv_scores)
    std_recall = np.std(cv_scores)

    print(f"\n[RESULT] Baseline Model Cross-Validation Recall Scores: {cv_scores}")
    print(f"[RESULT] Average Recall: {mean_recall:.4f}")
    print(f"[RESULT] Standard Deviation of Recall: {std_recall:.4f}")

    # --- Save the Baseline Performance Report ---
    try:
        report_path = os.path.join(reports_dir, "03_baseline_model_performance.txt")
        with open(report_path, "w") as f:
            f.write("Baseline Decision Tree Model Performance (5-fold Cross-Validation):\n\n")
            f.write(f"Scoring Metric: Recall\n\n")
            f.write(f"Individual Fold Scores: {cv_scores}\n")
            f.write(f"Average Recall: {mean_recall:.4f}\n")
            f.write(f"Standard Deviation of Recall: {std_recall:.4f}\n")
        print(f"\n[SUCCESS] Performance report saved to '{report_path}'.")
    except Exception as e:
        print(f"[ERROR] Could not save performance report. Reason: {e}")

    print("\n--- Stage 3: Baseline Model Training & Evaluation Finished ---")

if __name__ == "__main__":
    main()

