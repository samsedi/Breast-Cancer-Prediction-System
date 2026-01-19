import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the saved model and tools
model = joblib.load('model/breast_cancer_model.pkl')
scaler = joblib.load('model/scaler.pkl')
le = joblib.load('model/label_encoder.pkl')

st.title("🩺 Breast Cancer Prediction System")
st.markdown("*Educational purposes only. Not a medical diagnostic tool.*")

# User Input
st.subheader("Input Tumor Features")
col1, col2 = st.columns(2)

with col1:
    radius = st.number_input("Radius Mean", value=14.0)
    texture = st.number_input("Texture Mean", value=19.0)
    perimeter = st.number_input("Perimeter Mean", value=92.0)

with col2:
    area = st.number_input("Area Mean", value=650.0)
    smoothness = st.number_input("Smoothness Mean", value=0.1)

if st.button("Predict Diagnosis"):
    # Preprocess input
    input_data = np.array([[radius, texture, perimeter, area, smoothness]])
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)
    result = le.inverse_transform(prediction)[0]

    # Display result
    if result == 'Malignant':
        st.error(f"The predicted diagnosis is: **{result}**")
    else:
        st.success(f"The predicted diagnosis is: **{result}**")