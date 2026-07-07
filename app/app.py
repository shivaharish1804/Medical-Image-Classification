"""
app.py — Medical Image Classification Streamlit App
Predicts chest X-ray diagnosis: Normal / Pneumonia / COVID-19
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

# Page config
st.set_page_config(
    page_title="Medical Image Classifier",
    page_icon="🏥",
    layout="wide"
)

# Load model
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pkl')
SCALER_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler.pkl')
LE_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'label_encoder.pkl')
FEATURES_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'feature_names.pkl')

@st.cache_resource
def load_model():
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        le = joblib.load(LE_PATH)
        features = joblib.load(FEATURES_PATH)
        return model, scaler, le, features
    except FileNotFoundError as e:
        st.error(f"Model not found. Run the notebook first to train it. ({e})")
        return None, None, None, None

model, scaler, le, feature_names = load_model()

# Header
st.title("🏥 Medical Image Classification")
st.markdown("#### Chest X-Ray Diagnosis: Normal vs Pneumonia vs COVID-19")
st.markdown("Analyze chest X-ray features and predict the diagnosis using Machine Learning.")
st.divider()

if model is not None:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("📋 Patient & Image Features")

        patient_age = st.slider("Patient Age", 18, 85, 45)
        patient_gender = st.selectbox("Patient Gender", ["Male", "Female"])
        image_quality = st.selectbox("Image Quality", ["Good", "Fair", "Poor"])

        st.markdown("**Image Features**")
        mean_intensity = st.slider("Mean Intensity", -3.0, 3.0, 0.0, 0.1)
        std_intensity = st.slider("Std Intensity", -3.0, 3.0, 0.0, 0.1)
        contrast = st.slider("Contrast", -3.0, 3.0, 0.0, 0.1)
        lung_opacity = st.slider("Lung Opacity", -3.0, 3.0, 0.0, 0.1)
        infiltrate_score = st.slider("Infiltrate Score", -3.0, 3.0, 0.0, 0.1)
        consolidation = st.slider("Consolidation", -3.0, 3.0, 0.0, 0.1)
        entropy = st.slider("Entropy", -3.0, 3.0, 0.0, 0.1)
        edge_density = st.slider("Edge Density", -3.0, 3.0, 0.0, 0.1)

        predict_btn = st.button("🔍 Predict Diagnosis", use_container_width=True, type="primary")

    with col2:
        st.subheader("📊 Prediction Results")

        if predict_btn:
            # Build feature vector
            input_dict = {
                'mean_intensity': mean_intensity,
                'std_intensity': std_intensity,
                'contrast': contrast,
                'correlation': 0.0,
                'energy': 0.0,
                'homogeneity': 0.0,
                'entropy': entropy,
                'kurtosis': 0.0,
                'skewness': 0.0,
                'edge_density': edge_density,
                'texture_coarseness': 0.0,
                'brightness': 0.0,
                'sharpness': 0.0,
                'noise_level': 0.0,
                'lung_opacity': lung_opacity,
                'infiltrate_score': infiltrate_score,
                'consolidation': consolidation,
                'air_bronchogram': 0.0,
                'pleural_effusion': 0.0,
                'cardiomegaly': 0.0,
                'patient_age': patient_age
            }

            input_df = pd.DataFrame([input_dict])[feature_names]
            input_scaled = scaler.transform(input_df)
            prediction = model.predict(input_scaled)[0]
            probabilities = model.predict_proba(input_scaled)[0]
            diagnosis = le.inverse_transform([prediction])[0]

            # Show result
            color_map = {"Normal": "🟢", "Pneumonia": "🔴", "COVID-19": "🔵"}
            st.markdown(f"## {color_map.get(diagnosis, '⚪')} Predicted Diagnosis: **{diagnosis}**")

            # Probability bars
            st.markdown("**Confidence Scores:**")
            for cls, prob in zip(le.classes_, probabilities):
                st.progress(float(prob), text=f"{cls}: {prob:.1%}")

            # Risk level
            max_prob = max(probabilities)
            if max_prob > 0.8:
                st.success("✅ High confidence prediction")
            elif max_prob > 0.6:
                st.warning("⚠️ Moderate confidence — consider clinical review")
            else:
                st.error("❗ Low confidence — radiologist review strongly recommended")

            # Disclaimer
            st.info("⚕️ This tool is for research purposes only. Always consult a qualified radiologist for clinical decisions.")

        else:
            st.info("👈 Adjust the feature sliders and click **Predict Diagnosis** to get results.")

            # Show EDA plot if available
            eda_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'eda_plots.png')
            if os.path.exists(eda_path):
                st.image(eda_path, caption="Dataset EDA Overview", use_column_width=True)

    # Model performance section
    st.divider()
    st.subheader("📈 Model Performance")

    eval_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'model_evaluation.png')
    feat_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'feature_importance.png')

    c1, c2 = st.columns(2)
    if os.path.exists(eval_path):
        c1.image(eval_path, caption="Model Evaluation", use_column_width=True)
    if os.path.exists(feat_path):
        c2.image(feat_path, caption="Feature Importance", use_column_width=True)
