# 04_hyperparameter_tuning.py

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier

def main():
    """
    Main function to perform hyperparameter tuning using GridSearchCV to find
    the best Decision Tree model, and then serialize the best pipeline.
    """
    print("--- Stage 4: Hyperparameter Tuning & Model Serialization Started ---")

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

    # --- Re-define Preprocessing Pipeline (same as Stage 3) ---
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
    
    # --- Hyperparameter Tuning using GridSearchCV ---
    print("\n--- Setting up GridSearchCV for Hyperparameter Tuning ---")

    # Create a pipeline with the preprocessor and a placeholder classifier
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(random_state=1))
    ])

    # Define the parameter grid to search, based on the notebook
    param_grid = {
        'classifier__criterion': ['gini', 'entropy'],
        'classifier__max_depth': [7, 8, 9, 10],
        'classifier__min_samples_leaf': [10, 15, 20],
        'classifier__min_samples_split': [20, 30, 40]
    }
    
    # Setup GridSearchCV
    # We optimize for 'recall' as decided in the previous stage
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='recall',
        cv=5,
        n_jobs=-1,  # Use all available CPU cores
        verbose=1   # Show progress
    )

    print("\n[INFO] Starting the grid search... This may take a few minutes.")
    grid_search.fit(X_train, y_train)
    print("[SUCCESS] Grid search completed.")

    # --- Reporting Best Results ---
    print("\n--- Best Model Found ---")
    print(f"[RESULT] Best Hyperparameters: {grid_search.best_params_}")
    print(f"[RESULT] Best Cross-Validation Recall Score: {grid_search.best_score_:.4f}")

    # --- Save the Tuning Report ---
    try:
        report_path = os.path.join(reports_dir, "04_hyperparameter_tuning_summary.txt")
        with open(report_path, "w") as f:
            f.write("Hyperparameter Tuning Summary (GridSearchCV):\n\n")
            f.write(f"Scoring Metric: Recall\n\n")
            f.write(f"Best Hyperparameters Found:\n{grid_search.best_params_}\n\n")
            f.write(f"Best Cross-Validation Recall Score: {grid_search.best_score_:.4f}\n")
        print(f"\n[SUCCESS] Tuning report saved to '{report_path}'.")
    except Exception as e:
        print(f"[ERROR] Could not save tuning report. Reason: {e}")

    # --- Serialize the Best Model (Entire Pipeline) ---
    best_pipeline = grid_search.best_estimator_
    model_path = os.path.join(models_dir, "extraa_learn_best_model.joblib")
    
    print(f"\n[INFO] Serializing the best pipeline to '{model_path}'...")
    try:
        joblib.dump(best_pipeline, model_path)
        print("[SUCCESS] Best pipeline serialized successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to serialize the model. Reason: {e}")

    print("\n--- Stage 4: Hyperparameter Tuning & Model Serialization Finished ---")

if __name__ == "__main__":
    main()

