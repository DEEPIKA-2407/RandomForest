import streamlit as st
import pandas as pd
import pickle

# Title
st.title("🍇 Raisin Classification App")
st.write("Predict whether the raisin is Kecimen or Besni")

# Load model
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model = load_model()

# Load dataset (to get column names)
df = pd.read_csv("Raisin_Dataset.csv")
df["Class"] = df["Class"].map({"Kecimen": 1, "Besni": 0})
X = df.drop(columns=["Class"])

# Sidebar input
st.sidebar.header("Enter Feature Values")

input_data = {}
for col in X.columns:
    value = st.sidebar.number_input(f"{col}", float(X[col].min()), float(X[col].max()))
    input_data[col] = value

# Convert input to DataFrame
input_df = pd.DataFrame([input_data])

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.success("Prediction: Kecimen 🍇")
    else:
        st.success("Prediction: Besni 🍇")