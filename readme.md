# ExtraaLearn Lead Conversion Prediction – Custom ML Pipeline

This repository contains a complete, production-ready machine learning pipeline for predicting lead conversion for the ExtraaLearn EdTech platform. The solution is designed for robust, reproducible, and automated deployment, including a Streamlit web app for interactive predictions.

## Project Structure

- **01_data_cleaning.py**  
  Loads raw data, performs cleaning (duplicates, missing values), and generates data quality reports.

- **02_preprocessing_and_split.py**  
  Applies outlier treatment and splits the cleaned data into training and test sets.

- **03_baseline_model_training.py / 03_baseline_model_training_v2.py**  
  Defines preprocessing pipelines and trains a baseline Decision Tree model with cross-validation.

- **04_hyperparameter_tuning.py / 04b_randomized_search_tuning.py / 04d_saturation_search_tuning.py**  
  Performs hyperparameter optimization using GridSearchCV and RandomizedSearchCV to maximize recall and overall model performance.

- **05_final_model_evaluation.py**  
  Loads the best model and evaluates its performance on the unseen test set, generating classification reports and confusion matrices.

- **06_deploy_to_huggingface.py**  
  Automates the deployment of the Streamlit app and model to Hugging Face Spaces, making the solution accessible online.

- **deployment/**  
  - `app.py`: Streamlit web application for lead conversion prediction.
  - `requirements.txt`: Python dependencies for the app.
  - `Dockerfile`: Containerization instructions for Hugging Face Spaces.
  - `extraa_learn_extensive_random_model.joblib`: Serialized best model pipeline.

## Key Features

- Modular, step-by-step scripts for each stage of the ML workflow.
- Automated reporting and data quality checks.
- Advanced hyperparameter tuning for optimal model selection.
- Ready-to-deploy Streamlit app with user-friendly interface.
- Programmatic deployment to Hugging Face Spaces for easy sharing and scalability.

## Getting Started

1. Place your raw data (`leads.csv`) in the `data/` directory.
2. Run each script in order (`01_data_cleaning.py` → `06_deploy_to_huggingface.py`).
3. The final Streamlit app will be available online via Hugging Face Spaces.

## Requirements

- Python 3.10+
- See `deployment/requirements.txt` for all dependencies.

## Author

Developed by Erneski Coronado.
