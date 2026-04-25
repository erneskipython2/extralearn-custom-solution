# app.py (Final Version)

import streamlit as st
import pandas as pd
import joblib
import os

# --- Configuración de la Página y Barra Lateral ---
st.set_page_config(page_title="ExtraaLearn Lead Conversion Prediction", layout="wide")

# Añade tu nombre a la barra lateral
st.sidebar.title("Project by:")
st.sidebar.header("Erneski Coronado")
st.sidebar.markdown("---")

# Resumen del proyecto en la barra lateral
with st.sidebar.expander("📖 Project Workflow Summary"):
    st.markdown("""
    This application is the result of a rigorous 7-step Machine Learning pipeline:

    **1. Data Cleaning & Reporting:**
    Loaded the raw data, handled duplicates, and generated automated reports on data quality.

    **2. Preprocessing & Splitting:**
    Applied outlier treatment (capping) and securely split the data into training and test sets.

    **3. Baseline Model Training:**
    Built and evaluated a baseline Decision Tree model using cross-validation to establish a performance benchmark.

    **4. Hyperparameter Tuning (Grid Search):**
    Performed an initial optimization using `GridSearchCV` to find a better set of parameters.

    **5. Advanced Tuning (Randomized Search):**
    Conducted multiple, increasingly exhaustive experiments with `RandomizedSearchCV` to explore a wider parameter space and maximize the Recall metric.

    **6. Final Model Selection & Evaluation:**
    Chose the best performing model from all experiments and evaluated it on the unseen test set to get a final, honest performance score.

    **7. Deployment:**
    This Streamlit application was deployed programmatically to Hugging Face Spaces to make the model accessible and interactive.
    """)

# --- Título Principal de la Aplicación ---
st.title('ExtraaLearn - Lead Conversion Prediction')
st.write("This app predicts whether a lead is likely to convert to a paid customer.")
st.markdown("---")


# --- Cargar el Modelo (Sin cambios) ---
model_path = "extraa_learn_extensive_random_model.joblib"

@st.cache_resource
def load_model(path):
    try:
        model = joblib.load(path)
        return model
    except FileNotFoundError:
        st.error(f"Error: Model file not found at '{path}'. Make sure it's uploaded to the Space.")
        return None
    except Exception as e:
        st.error(f"An error occurred while loading the model: {e}")
        return None

model = load_model(model_path)

if model:
    # --- Interfaz de Usuario para Entrada de Datos (Sin cambios) ---
    st.header("Enter Lead Information")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider('Age', 18, 70, 30)
        current_occupation = st.selectbox('Current Occupation', ['Professional', 'Unemployed', 'Student'])
        first_interaction = st.selectbox('First Interaction', ['Website', 'Mobile App'])
        profile_completed = st.select_slider('Profile Completion', ['Low', 'Medium', 'High'])

    with col2:
        website_visits = st.slider('Number of Website Visits', 0, 50, 5)
        time_spent_on_website = st.slider('Time Spent on Website (seconds)', 0, 3000, 300)
        page_views_per_visit = st.slider('Average Page Views per Visit', 0.0, 10.0, 2.5, 0.1)
        last_activity = st.selectbox('Last Activity', ['Email Activity', 'Phone Activity', 'Website Activity'])
    
    with col3:
        st.write("Marketing Channel Information:")
        print_media_type1 = st.radio("Seen Ad in Newspaper?", ('No', 'Yes'))
        print_media_type2 = st.radio("Seen Ad in Magazine?", ('No', 'Yes'))
        digital_media = st.radio("Seen Ad on Digital Media?", ('No', 'Yes'))
        educational_channels = st.radio("Heard through Edu Channels?", ('No', 'Yes'))
        referral = st.radio("Came through a Referral?", ('No', 'Yes'))

    st.markdown("---")

    # --- Predicción (Sin cambios) ---
    if st.button('Predict Conversion', type="primary"):
        input_data = pd.DataFrame({
            'age': [age], 'current_occupation': [current_occupation], 'first_interaction': [first_interaction],
            'profile_completed': [profile_completed], 'website_visits': [website_visits], 
            'time_spent_on_website': [time_spent_on_website], 'page_views_per_visit': [page_views_per_visit],
            'last_activity': [last_activity], 'print_media_type1': [print_media_type1],
            'print_media_type2': [print_media_type2], 'digital_media': [digital_media],
            'educational_channels': [educational_channels], 'referral': [referral]
        })

        try:
            prediction = model.predict(input_data)[0]
            prediction_proba = model.predict_proba(input_data)[0]

            st.subheader('Prediction Result')
            if prediction == 1:
                st.success('✅ This lead is LIKELY to convert!')
                st.write(f"Confidence (Probability of Conversion): {prediction_proba[1]:.2%}")
            else:
                st.warning('❌ This lead is UNLIKELY to convert.')
                st.write(f"Confidence (Probability of Non-Conversion): {prediction_proba[0]:.2%}")
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
else:
    st.info("Model could not be loaded. The prediction service is unavailable.")

