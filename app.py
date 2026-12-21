
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("heart_disease_model.pkl")

st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient's details below.")

# Input fields
age = st.number_input("Age", min_value=1, max_value=120, value=50)

sex = st.selectbox("Sex", ["Male", "Female"])

cp = st.selectbox("Chest Pain Type", [
    "typical angina",
    "atypical angina",
    "non-anginal",
    "asymptomatic"
])

trestbps = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=120)

chol = st.number_input("Cholesterol", min_value=50, max_value=700, value=200)

fbs = st.selectbox("Fasting Blood Sugar", [False, True])

restecg = st.selectbox("Resting ECG", [
    "normal",
    "lv hypertrophy",
    "st-t abnormality"
])

thalch = st.number_input("Maximum Heart Rate", min_value=50, max_value=250, value=150)

exang = st.selectbox("Exercise-Induced Angina", [False, True])

oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=10.0, value=1.0)

slope = st.selectbox("Slope", [
    "upsloping",
    "flat",
    "downsloping"
])

# Prediction button
if st.button("Predict"):
    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalch": thalch,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.warning("Model prediction: Heart disease detected.")
    else:
        st.success("Model prediction: No heart disease detected.")

    st.write(f"Model positive-class probability: {probability:.2%}")

st.caption("Educational demonstration only. This model is not a medical diagnostic tool.")
