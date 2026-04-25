# 04d_saturation_search_tuning.py

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import randint

def main():
    """
    Main function to perform a final, exhaustive hyperparameter tuning using 
    RandomizedSearchCV with a very high number of iterations ("Saturation Search").
    """
    print("--- Stage 4d: Saturation Search Started ---")
    print("[WARNING] This is a very extensive search and may take a significant amount of time.")

    # --- Define Paths and Load Data ---
    data_dir = "data"
    reports_dir = "reports"
    models_dir = "models"
    
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    X_train_path = os.path.join(data_dir, "X_train.csv")
    y_train_path = os.path.join(data_dir, "y_train.csv")

    print("\n[INFO] Loading training data...")
    try:
        X_train = pd.read_csv(X_train_path)
        y_train = pd.read_csv(y_train_path).squeeze()
        print("[SUCCESS] Training data loaded successfully.")
    except FileNotFoundError as e:
        print(f"[ERROR] Training data file not found. Details: {e}")
        return

    # --- Re-define Preprocessing Pipeline ---
    print("\n--- Defining Preprocessing Steps ---")
    numerical_features = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ], 
        remainder='passthrough'
    )
    
    # --- Hyperparameter Tuning using RandomizedSearchCV ---
    print("\n--- Setting up RandomizedSearchCV for Saturation Search ---")

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(random_state=1))
    ])

    # Refined parameter distributions based on previous findings
    param_dist = {
        'classifier__criterion': ['gini', 'entropy'],
        'classifier__max_depth': randint(7, 12),  # Focus on the 7-11 range
        'classifier__min_samples_leaf': randint(10, 25), # Focus on the 10-24 range
        'classifier__min_samples_split': randint(20, 40) # Focus on the 20-39 range
    }
    
    # *** KEY CHANGE: Massively increase the number of iterations ***
    n_iterations = 500
    
    random_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=n_iterations,
        scoring='recall',
        cv=5,
        n_jobs=-1,
        verbose=1,
        random_state=1
    )

    print(f"\n[INFO] Starting the saturation search with {n_iterations} iterations...")
    random_search.fit(X_train, y_train)
    print("[SUCCESS] Saturation search completed.")

    # --- Reporting and Saving ---
    print("\n--- Best Model Found (Saturation Search) ---")
    print(f"[RESULT] Best Hyperparameters: {random_search.best_params_}")
    print(f"[RESULT] Best Cross-Validation Recall Score: {random_search.best_score_:.4f}")

    report_path = os.path.join(reports_dir, "04d_saturation_search_summary.txt")
    with open(report_path, "w") as f:
        f.write("Saturation Search Hyperparameter Tuning Summary:\n\n")
        f.write(f"Number of Iterations: {n_iterations}\n")
        f.write(f"Scoring Metric: Recall\n\n")
        f.write(f"Best Hyperparameters Found:\n{random_search.best_params_}\n\n")
        f.write(f"Best Cross-Validation Recall Score: {random_search.best_score_:.4f}\n")
    print(f"\n[SUCCESS] Tuning report saved to '{report_path}'.")

    best_pipeline_random = random_search.best_estimator_
    model_path = os.path.join(models_dir, "extraa_learn_saturation_model.joblib")
    joblib.dump(best_pipeline_random, model_path)
    print(f"[SUCCESS] Best pipeline (saturation search) serialized to '{model_path}'.")

    print("\n--- Stage 4d: Saturation Search Finished ---")

if __name__ == "__main__":
    main()
