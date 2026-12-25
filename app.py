
import streamlit as st
import sys
import importlib.util

# Page configuration must be first Streamlit command
st.set_page_config(
    page_title="Medical Risk Detection",
    page_icon="🏥",
    layout="wide"
)

# Diagnostic information
st.title("Medical Risk Detection System")

st.write("Python version:", sys.version)

joblib_spec = importlib.util.find_spec("joblib")

st.write("Joblib module location:", joblib_spec)

if joblib_spec is None:
    st.error("Joblib is NOT installed in this environment.")
    st.stop()

# Import libraries
import pandas as pd
import joblib

st.success("Joblib imported successfully!")

# Load trained model
try:
    saved_data = joblib.load("model.pkl")

    model = saved_data["model"]
    feature_names = saved_data["feature_names"]

    st.success("ML model loaded successfully!")

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# Application interface
st.write(
    "Enter the required health information "
    "to generate a machine learning prediction."
)

st.warning(
    "Educational demonstration only. "
    "This tool is not a medical diagnosis."
)

with st.form("prediction_form"):

    st.subheader("Patient Information")

    input_values = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_names):

        with col1 if i % 2 == 0 else col2:
            input_values[feature] = st.number_input(
                feature,
                value=0.0,
                key=feature
            )

    submitted = st.form_submit_button("Predict")

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        prediction = model.predict(input_df)[0]

        st.subheader("Prediction Result")

        st.write("Predicted target value:", prediction)

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            for class_name, probability in zip(
                model.classes_, probabilities
            ):
                st.write(
                    f"Class {class_name}: {probability:.2%}"
                )
