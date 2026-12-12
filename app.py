
import os
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="MediPredict AI",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 MediPredict AI")
st.subheader("Disease Prediction from Medical Data")

st.write(
    "An educational machine-learning application "
    "that demonstrates disease-risk prediction."
)

st.warning(
    "This application is for educational purposes only. "
    "It is not a medical diagnosis or a substitute for professional care."
)

DISEASES = {
    "Heart Disease": "heart_disease",
    "Diabetes": "diabetes",
    "Breast Cancer": "breast_cancer"
}

disease = st.selectbox(
    "Choose a disease",
    list(DISEASES.keys())
)

folder = os.path.join("models", DISEASES[disease])
model_path = os.path.join(folder, "model.joblib")
metadata_path = os.path.join(folder, "metadata.json")

if not os.path.exists(model_path) or not os.path.exists(metadata_path):
    st.info(
        f"The {disease} model has not been trained yet. "
        "Run the GitHub Actions training workflow first."
    )
    st.stop()

model = joblib.load(model_path)

with open(metadata_path, "r", encoding="utf-8") as file:
    metadata = json.load(file)

st.markdown("---")
st.subheader(f"Enter {disease} Information")

st.caption(
    "Enter the available information accurately. "
    "The fields below are taken from the selected training dataset."
)

user_input = {}

with st.form("prediction_form"):
    for feature in metadata["features"]:
        feature_name = feature["name"]

        if feature["type"] == "numeric":
            minimum = feature["minimum"]
            maximum = feature["maximum"]
            default = feature["default"]

            if minimum == maximum:
                user_input[feature_name] = default
                st.text(f"{feature_name}: {default}")
            else:
                user_input[feature_name] = st.number_input(
                    feature_name,
                    min_value=float(minimum),
                    max_value=float(maximum),
                    value=float(default)
                )

        else:
            categories = feature["categories"]
            default = feature["default"]

            if not categories:
                st.error(f"No available choices for {feature_name}.")
                st.stop()

            default_index = (
                categories.index(default)
                if default in categories
                else 0
            )

            user_input[feature_name] = st.selectbox(
                feature_name,
                categories,
                index=default_index
            )

    submitted = st.form_submit_button(
        "🔍 Predict Disease Risk",
        use_container_width=True
    )

if submitted:
    input_df = pd.DataFrame([user_input])

    prediction = int(model.predict(input_df)[0])
    probability = model.predict_proba(input_df)[0]

    positive_probability = float(probability[1]) * 100

    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("The model predicts a positive result.")
    else:
        st.success("The model predicts a negative result.")

    st.metric(
        "Model-estimated positive-class probability",
        f"{positive_probability:.2f}%"
    )

    st.progress(
        min(max(positive_probability / 100, 0.0), 1.0)
    )

    st.caption(
        f"Best training algorithm: {metadata['best_algorithm']}"
    )

    st.caption(
        "This result is a machine-learning estimate, "
        "not a confirmed diagnosis."
    )

st.markdown("---")
st.caption("MediPredict AI | CodeAlpha Internship Project")
