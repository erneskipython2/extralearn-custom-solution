# 04b_randomized_search_tuning.py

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
    Main function to perform hyperparameter tuning using RandomizedSearchCV
    to explore a wider hyperparameter space for the Decision Tree model.
    """
    print("--- Stage 4b: Randomized Search Experiment Started ---")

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
    print("\n--- Setting up RandomizedSearchCV for Hyperparameter Tuning ---")

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(random_state=1))
    ])

    # Define a wider parameter distribution for random search
    # Instead of discrete points, we can use ranges.
    param_dist = {
        'classifier__criterion': ['gini', 'entropy'],
        'classifier__max_depth': randint(5, 15),  # Explore depths from 5 to 14
        'classifier__min_samples_leaf': randint(10, 50), # Explore from 10 to 49
        'classifier__min_samples_split': randint(20, 100) # Explore from 20 to 99
    }
    
    # Setup RandomizedSearchCV
    # n_iter controls how many random combinations are tried.
    # 70 is comparable to the 72 combinations of our previous grid search.
    random_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=70,  # Number of parameter settings that are sampled
        scoring='recall',
        cv=5,
        n_jobs=-1,
        verbose=1,
        random_state=1 # For reproducibility of the search
    )

    print("\n[INFO] Starting the randomized search... This may take a few minutes.")
    random_search.fit(X_train, y_train)
    print("[SUCCESS] Randomized search completed.")

    # --- Reporting Best Results ---
    print("\n--- Best Model Found (Randomized Search) ---")
    print(f"[RESULT] Best Hyperparameters: {random_search.best_params_}")
    print(f"[RESULT] Best Cross-Validation Recall Score: {random_search.best_score_:.4f}")

    # --- Save the Tuning Report ---
    try:
        report_path = os.path.join(reports_dir, "04b_randomized_search_summary.txt")
        with open(report_path, "w") as f:
            f.write("Randomized Search Hyperparameter Tuning Summary:\n\n")
            f.write(f"Scoring Metric: Recall\n\n")
            f.write(f"Best Hyperparameters Found:\n{random_search.best_params_}\n\n")
            f.write(f"Best Cross-Validation Recall Score: {random_search.best_score_:.4f}\n")
        print(f"\n[SUCCESS] Tuning report saved to '{report_path}'.")
    except Exception as e:
        print(f"[ERROR] Could not save tuning report. Reason: {e}")

    # --- Serialize the Best Model from this experiment ---
    # We can decide later which model to carry forward to the final stage.
    best_pipeline_random = random_search.best_estimator_
    model_path = os.path.join(models_dir, "extraa_learn_random_search_model.joblib")
    
    print(f"\n[INFO] Serializing the best pipeline from random search to '{model_path}'...")
    try:
        joblib.dump(best_pipeline_random, model_path)
        print("[SUCCESS] Best pipeline (random search) serialized successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to serialize the model. Reason: {e}")

    print("\n--- Stage 4b: Randomized Search Experiment Finished ---")

if __name__ == "__main__":
    main()

