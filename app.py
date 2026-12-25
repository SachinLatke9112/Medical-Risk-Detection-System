
import streamlit as st
import pandas as pd
import joblib

# Load trained model
saved_data = joblib.load("model.pkl")
model = saved_data["model"]
feature_names = saved_data["feature_names"]

# Page configuration
st.set_page_config(
    page_title="Medical Risk Detection",
    page_icon="🏥",
    layout="wide"
)

# Website heading
st.title("🏥 Medical Risk Detection System")
st.write(
    "Enter the required health information "
    "to generate a machine learning risk prediction."
)

st.warning(
    "Educational demonstration only. "
    "This tool is not a medical diagnosis."
)

# Input form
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

            st.write("Model output probabilities:")

            for class_name, probability in zip(
                model.classes_, probabilities
            ):
                st.write(
                    f"Class {class_name}: {probability:.2%}"
                )
