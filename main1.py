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
    with st.spinner("🔍 Analyzing image..."):
        predictions = model.predict(preprocessed_img)
        predicted_class_index = np.argmax(predictions, axis=1)[0]
        predicted_class_name = class_indices[predicted_class_index]
    return predicted_class_name


# ========== Streamlit UI ==========
st.set_page_config(
    page_title="Alzheimer’s & Parkinson’s Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ========== Sidebar ==========
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/942/942748.png", width=120)
    st.title("🧠 Disease Classifier")
    st.markdown(
        """
        Upload an MRI scan and our AI model will classify it as:
        - **Alzheimer’s Disease**
        - **Healthy (Control)**
        - **Parkinson’s Disease**

        ### How It Works:
        1️⃣ Upload an MRI image  
        2️⃣ Click **Classify**  
        3️⃣ View the AI's Prediction 🎯  
        """,
        unsafe_allow_html=True,
    )

# ========== Main Content ==========
st.markdown("<h1 style='text-align: center; color: #4A90E2;'>Alzheimer’s & Parkinson’s Disease Classifier</h1>",
            unsafe_allow_html=True)
st.write("## Upload an MRI scan to predict the condition.")

# Upload File
uploaded_image = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_image is not None:
    image = Image.open(uploaded_image)

    # Display Image Preview
    st.markdown("### 🖼 Uploaded Image:")
    st.image(image, caption="Preview", use_column_width=True, output_format="auto")

    # Centered Classification Button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔍 Classify", use_container_width=True):
            prediction = predict_image_class(model, image)
            st.success(f"🎯 **Prediction:** {prediction}")

# ========== Footer ==========
st.markdown(
    "<hr><p style='text-align: center; font-size: 14px;'>🚀 Developed with ❤️ by [Your Name]</p>",
    unsafe_allow_html=True
)
