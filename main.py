import streamlit as st
import numpy as np
import pickle

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Iris Classifier 🌸",
    page_icon="🌿",
    layout="centered"
)


# -------------------------------
# Load Model & Scaler
# -------------------------------
@st.cache_resource
def load_model():
    with open("tuned_rf_model.pkl", "rb") as model_file:
        model = pickle.load(model_file)
    with open("rf_scaler.pkl", "rb") as scaler_file:
        scaler = pickle.load(scaler_file)
    return model, scaler


model, scaler = load_model()

# -------------------------------
# Title Section
# -------------------------------
st.markdown(
    """
    <h1 style='text-align: center; color: #4CAF50;'>🌸 Iris Flower Classification</h1>
    <p style='text-align: center;'>Predict the species of an Iris flower using Machine Learning</p>
    """,
    unsafe_allow_html=True
)

st.write("---")

# -------------------------------
# Sidebar Inputs
# -------------------------------
st.sidebar.header("🌿 Input Features")

sepal_length = st.sidebar.slider("Sepal Length", 4.0, 8.0, 5.5)
sepal_width = st.sidebar.slider("Sepal Width", 2.0, 4.5, 3.0)
petal_length = st.sidebar.slider("Petal Length", 1.0, 7.0, 4.0)
petal_width = st.sidebar.slider("Petal Width", 0.1, 2.5, 1.2)

# -------------------------------
# Prediction Button
# -------------------------------
if st.button("🔍 Predict Species"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)[0]

    # Class Mapping
    classes = ["Setosa 🌱", "Versicolor 🌿", "Virginica 🌸"]

    # -------------------------------
    # Output Section
    # -------------------------------
    st.success("Prediction Complete!")

    st.markdown(
        f"""
        <div style='padding: 20px; border-radius: 10px; background-color: #f0f8ff;'>
            <h2 style='text-align: center; color: #333;'>🌼 Predicted Species</h2>
            <h1 style='text-align: center; color: #4CAF50;'>{classes[prediction]}</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

# -------------------------------
# Footer
# -------------------------------
st.write("---")
st.markdown(
    "<p style='text-align: center;'>Built with ❤️ using Streamlit</p>",
    unsafe_allow_html=True
)