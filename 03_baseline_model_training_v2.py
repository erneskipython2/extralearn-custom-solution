# 03_baseline_model_training_v2.py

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
    Version 2: Correctly handles all categorical features.
    """
    print("--- Stage 3 (v2): Baseline Model Training & Evaluation Started ---")

    # --- Define Paths and Load Data ---
    data_dir = "data"
    reports_dir = "reports"
    
    X_train_path = os.path.join(data_dir, "X_train.csv")
    y_train_path = os.path.join(data_dir, "y_train.csv")
    
    os.makedirs(reports_dir, exist_ok=True)

    print("\n[INFO] Loading training data...")
    try:
        X_train = pd.read_csv(X_train_path)
        y_train = pd.read_csv(y_train_path).squeeze()
        print("[SUCCESS] Training data loaded successfully.")
    except FileNotFoundError as e:
        print(f"[ERROR] Training data file not found. Details: {e}")
        return

    # --- Define Preprocessing Pipeline ---
    print("\n--- Defining Preprocessing Steps ---")

    # Identify numerical and categorical columns from the training data
    numerical_features = X_train.select_dtypes(include=np.number).columns.tolist()
    
    # *** FIX: Identify ALL object/categorical columns for encoding ***
    categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    
    print(f"[INFO] Numerical features identified: {numerical_features}")
    print(f"[INFO] Categorical features identified: {categorical_features}")

    # Create the preprocessing pipelines
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False))
        # Using drop='first' is a good practice to avoid multicollinearity
    ])

    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ], 
        remainder='passthrough'
    )
    print("[INFO] Preprocessing pipeline defined successfully.")

    # --- Define and Evaluate Baseline Model ---
    print("\n--- Building and Evaluating Baseline Decision Tree Model ---")

    baseline_model = DecisionTreeClassifier(random_state=1)

    full_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', baseline_model)
    ])
    
    # --- Evaluate using Cross-Validation ---
    print("[INFO] Evaluating model using 5-fold cross-validation...")
    try:
        cv_scores = cross_val_score(full_pipeline, X_train, y_train, cv=5, scoring='recall')
        
        mean_recall = np.mean(cv_scores)
        std_recall = np.std(cv_scores)

        print(f"\n[RESULT] Baseline Model Cross-Validation Recall Scores: {cv_scores}")
        print(f"[RESULT] Average Recall: {mean_recall:.4f}")
        print(f"[RESULT] Standard Deviation of Recall: {std_recall:.4f}")

        # --- Save the Baseline Performance Report ---
        report_path = os.path.join(reports_dir, "03_baseline_model_performance.txt")
        with open(report_path, "w") as f:
            f.write("Baseline Decision Tree Model Performance (5-fold Cross-Validation):\n\n")
            f.write(f"Scoring Metric: Recall\n\n")
            f.write(f"Individual Fold Scores: {cv_scores}\n")
            f.write(f"Average Recall: {mean_recall:.4f}\n")
            f.write(f"Standard Deviation of Recall: {std_recall:.4f}\n")
        print(f"\n[SUCCESS] Performance report saved to '{report_path}'.")

    except Exception as e:
        print(f"\n[ERROR] An error occurred during cross-validation. Details:\n{e}")

    print("\n--- Stage 3 (v2): Baseline Model Training & Evaluation Finished ---")

if __name__ == "__main__":
    main()

