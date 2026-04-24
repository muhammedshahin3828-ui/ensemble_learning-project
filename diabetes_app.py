import streamlit as st
import joblib
import numpy as np
import os

st.title("🩺 Diabetes Prediction App")

# Load model
model_path = os.path.join(os.path.dirname(__file__), "models", "diabetes_model.pkl")
model = joblib.load(model_path)

st.write("Enter patient details:")

# Inputs
age = st.number_input("Age")
bmi = st.number_input("BMI")
bp = st.number_input("Blood Pressure")

# Feature array (10 features required)
features = np.zeros(10)
features[0] = age
features[2] = bmi
features[3] = bp

# Predict
if st.button("Predict"):
    prediction = model.predict([features])
    st.success(f"Diabetes Score: {prediction[0]:.2f}")