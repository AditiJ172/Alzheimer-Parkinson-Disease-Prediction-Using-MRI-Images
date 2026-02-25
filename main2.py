import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # Disable oneDNN optimizations if causing issues

import json
from PIL import Image
import numpy as np
from tensorflow import keras
import streamlit as st

# ========== Load Class Indices ==========
json_path = os.path.join(os.path.dirname(__file__), "class_indices.json")

if not os.path.exists(json_path):
    raise FileNotFoundError(f"File not found: {json_path}")

with open(json_path, "r") as f:
    class_indices = json.load(f)

# Ensure dictionary keys are integers
class_indices = {int(k): v for k, v in class_indices.items()}

# ========== Load Model ==========
working_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(working_dir, "trained_model", "alzheimer_disease_prediction_model (1).keras")

model = keras.models.load_model(model_path, compile=False)


# ========== Image Preprocessing Function ==========
def load_and_preprocess_image(image, target_size=(224, 224)):
    img = image.convert("RGB")
    img = img.resize(target_size)
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array.astype('float32') / 255.0
    return img_array


# ========== Prediction Function ==========
def predict_image_class(model, image):
    preprocessed_img = load_and_preprocess_image(image)
    with st.spinner("🔍 Analyzing MRI Scan..."):
        predictions = model.predict(preprocessed_img)
        predicted_class_index = np.argmax(predictions, axis=1)[0]
        predicted_class_name = class_indices[predicted_class_index]
    return predicted_class_name


# ========== Streamlit Medical-Themed UI ==========
st.set_page_config(
    page_title="Alzheimer’s & Parkinson’s AI Diagnosis",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ========== Custom CSS for High-End Medical UI/UX ==========
st.markdown(
    """
    <style>
        body {
            background-color: #f5f7fa;
            font-family: 'Arial', sans-serif;
        }
        .stApp {
            background-color: #ffffff;
            padding: 10px;
        }
        .title {
            font-size: 42px;
            font-weight: bold;
            color: #2c3e50;
            text-align: center;
            margin-bottom: 10px;
        }
        .subtitle {
            font-size: 20px;
            color: #4A90E2;
            text-align: center;
            font-weight: bold;
        }
        .prediction-box {
            background-color: #e8f0fe;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            font-size: 24px;
            font-weight: bold;
            color: #2c3e50;
            margin-top: 15px;
        }
        .stButton > button {
            background-color: #3498db;
            color: white;
            font-size: 20px;
            padding: 12px 25px;
            border-radius: 8px;
            transition: 0.3s;
        }
        .stButton > button:hover {
            background-color: #217dbb;
        }
        .stFileUploader label {
            font-size: 16px;
            font-weight: bold;
            color: #2c3e50;
        }
        .footer {
            text-align: center;
            font-size: 14px;
            margin-top: 20px;
            color: #7f8c8d;
        }
        .animated-box {
            animation: fadeIn 1s ease-in-out;
        }
        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ========== Sidebar with Medical Theme ==========
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/942/942748.png", width=120)
    st.title("🩺 AI Diagnosis")
    st.markdown(
        """
        **Upload an MRI scan**, and our AI will classify it as:
        - 🧠 **Alzheimer’s Disease**
        - ✅ **Healthy (Control)**
        - 🏥 **Parkinson’s Disease**

        ### **Instructions**
        1️⃣ Upload an MRI image  
        2️⃣ Click **Analyze Scan**  
        3️⃣ View AI’s Diagnosis  
        """,
        unsafe_allow_html=True,
    )

# ========== Main Content ==========
st.markdown("<div class='title animated-box'>AI-Powered Brain Disease Diagnosis</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload an MRI scan to detect Alzheimer’s or Parkinson’s Disease</div>",
            unsafe_allow_html=True)

uploaded_image = st.file_uploader("📂 Upload an MRI Scan", type=["jpg", "jpeg", "png"])

if uploaded_image is not None:
    image = Image.open(uploaded_image)

    # Image Preview with Proper Sizing
    st.markdown("### 🖼 MRI Scan Preview:")
    st.image(image, caption="MRI Scan", width=300, use_column_width=False)  # Smaller preview

    # Centered Classification Button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔬 Analyze Scan", use_container_width=True):
            prediction = predict_image_class(model, image)
            st.markdown(f"<div class='prediction-box animated-box'>🩺 AI Diagnosis: {prediction}</div>",
                        unsafe_allow_html=True)

# ========== Footer ==========
st.markdown("<p class='footer'>🚀 Developed for Advanced Medical Diagnostics</p>", unsafe_allow_html=True)
