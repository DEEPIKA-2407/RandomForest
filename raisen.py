import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Page config
st.set_page_config(page_title="Raisin Classifier", page_icon="🍇")

# Title
st.title("🍇 Raisin Classification App")
st.write("Predict whether the raisin is **Kecimen** or **Besni**")

# Load model
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

# Feature names (IMPORTANT: from your training)
columns = [
    "Area",
    "MajorAxisLength",
    "MinorAxisLength",
    "Eccentricity",
    "ConvexArea",
    "Extent",
    "Perimeter"
]

# Sidebar input
st.sidebar.header("🔧 Enter Feature Values")

input_data = {}
for col in columns:
    input_data[col] = st.sidebar.number_input(
        label=col,
        value=0.0
    )

# Convert to DataFrame
input_df = pd.DataFrame([input_data])

# Show input
st.subheader("📊 Input Features")
st.write(input_df)

# Prediction
if st.button("Predict"):
    try:
        prediction = model.predict(input_df)[0]

        if prediction == 1:
            st.success("✅ Prediction: Kecimen 🍇")
        else:
            st.success("✅ Prediction: Besni 🍇")

    except Exception as e:
        st.error(f"Error: {e}")
