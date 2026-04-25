# 05_final_model_evaluation.py

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def main():
    """
    Main function to load the final trained model and evaluate its performance
    on the unseen test set.
    """
    print("--- Stage 5: Final Model Evaluation on Test Set Started ---")

    # --- Define Paths ---
    data_dir = "data"
    models_dir = "models"
    reports_dir = "reports"
    
    os.makedirs(reports_dir, exist_ok=True)

    # --- Load Model and Test Data ---
    model_path = os.path.join(models_dir, "extraa_learn_extensive_random_model.joblib")
    X_test_path = os.path.join(data_dir, "X_test.csv")
    y_test_path = os.path.join(data_dir, "y_test.csv")

    print("\n[INFO] Loading the final model and test data...")
    try:
        final_model = joblib.load(model_path)
        X_test = pd.read_csv(X_test_path)
        y_test = pd.read_csv(y_test_path).squeeze()
        print("[SUCCESS] Model and test data loaded successfully.")
    except FileNotFoundError as e:
        print(f"[ERROR] Required file not found. Details: {e}")
        print("[INFO] Please ensure all previous stages have been completed successfully.")
        return

    # --- Make Predictions on the Test Set ---
    print("\n[INFO] Making predictions on the test set...")
    y_pred = final_model.predict(X_test)

    # --- Generate and Save Final Performance Report ---
    print("[INFO] Generating final performance reports...")

    # 1. Classification Report (as text)
    try:
        report = classification_report(y_test, y_pred)
        print("\n--- Classification Report on Test Set ---")
        print(report)
        
        report_path = os.path.join(reports_dir, "05_final_classification_report.txt")
        with open(report_path, "w") as f:
            f.write("Final Model Performance - Classification Report (Test Set):\n\n")
            f.write(report)
        print(f"\n[SUCCESS] Classification report saved to '{report_path}'.")

    except Exception as e:
        print(f"[ERROR] Could not generate classification report. Reason: {e}")

    # 2. Confusion Matrix (as an image)
    try:
        cm = confusion_matrix(y_test, y_pred, labels=final_model.classes_)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=final_model.classes_)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(ax=ax)
        plt.title("Confusion Matrix - Test Set")
        
        # Save the figure
        cm_image_path = os.path.join(reports_dir, "05_final_confusion_matrix.png")
        plt.savefig(cm_image_path)
        print(f"[SUCCESS] Confusion matrix image saved to '{cm_image_path}'.")

    except Exception as e:
        print(f"[ERROR] Could not generate confusion matrix. Reason: {e}")

    print("\n--- Stage 5: Final Model Evaluation Finished ---")
    print("\nProject pipeline completed! Check the 'reports' folder for final results.")


if __name__ == "__main__":
    main()
