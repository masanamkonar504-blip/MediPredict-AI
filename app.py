import streamlit as st

st.set_page_config(
    page_title="MediPredict AI",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 MediPredict AI")
st.subheader("Disease Prediction from Medical Data")

st.write(
    "An educational machine learning project "
    "for predicting disease risk using patient data."
)

st.info("Select a disease to get started.")

disease = st.selectbox(
    "Choose Disease",
    ["Heart Disease", "Diabetes", "Breast Cancer"]
)

st.write("Selected Disease:", disease)
