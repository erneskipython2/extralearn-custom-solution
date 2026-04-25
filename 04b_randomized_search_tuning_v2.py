# 04b_randomized_search_tuning_v2.py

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
    Main function to perform a more extensive hyperparameter tuning using 
    RandomizedSearchCV with an increased number of iterations.
    """
    print("--- Stage 4b (v2): Extensive Randomized Search Started ---")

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
    # This part remains the same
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
    print("\n--- Setting up RandomizedSearchCV for Extensive Tuning ---")

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(random_state=1))
    ])

    param_dist = {
        'classifier__criterion': ['gini', 'entropy'],
        'classifier__max_depth': randint(5, 20),         # Widened range slightly
        'classifier__min_samples_leaf': randint(10, 60), # Widened range slightly
        'classifier__min_samples_split': randint(20, 120)# Widened range slightly
    }
    
    # *** KEY CHANGE: Increase the number of iterations significantly ***
    n_iterations = 250 # Increased from 70 to 250
    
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

    print(f"\n[INFO] Starting the randomized search with {n_iterations} iterations...")
    random_search.fit(X_train, y_train)
    print("[SUCCESS] Randomized search completed.")

    # --- Reporting and Saving ---
    print("\n--- Best Model Found (Extensive Randomized Search) ---")
    print(f"[RESULT] Best Hyperparameters: {random_search.best_params_}")
    print(f"[RESULT] Best Cross-Validation Recall Score: {random_search.best_score_:.4f}")

    report_path = os.path.join(reports_dir, "04c_extensive_random_search_summary.txt")
    with open(report_path, "w") as f:
        f.write("Extensive Randomized Search Hyperparameter Tuning Summary:\n\n")
        f.write(f"Number of Iterations: {n_iterations}\n")
        f.write(f"Scoring Metric: Recall\n\n")
        f.write(f"Best Hyperparameters Found:\n{random_search.best_params_}\n\n")
        f.write(f"Best Cross-Validation Recall Score: {random_search.best_score_:.4f}\n")
    print(f"\n[SUCCESS] Tuning report saved to '{report_path}'.")

    best_pipeline_random = random_search.best_estimator_
    model_path = os.path.join(models_dir, "extraa_learn_extensive_random_model.joblib")
    joblib.dump(best_pipeline_random, model_path)
    print(f"[SUCCESS] Best pipeline (extensive random search) serialized to '{model_path}'.")

    print("\n--- Stage 4c: Extensive Randomized Search Finished ---")

if __name__ == "__main__":
    main()
