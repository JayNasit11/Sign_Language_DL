import streamlit as st
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from keras.utils import get_custom_objects
from PIL import Image
import pickle

# ----- CONSTANTS -----
MODEL_PATH = "cnn_model_gujarati.keras"   # Hybrid model path
SVM_PATH = "svm_model.joblib"
CLASS_MAP_PATH = "class_map_gujarati.pkl"
IMG_SIZE = (31, 31)  # Input size used in your hybrid model training

# ----- PAGE CONFIG -----
st.set_page_config(page_title="Gujarati Sign Language Recognition", layout="wide")

# ----- Custom Lambda function used in the model -----
def expand_dims_axis1(tensor):
    return tf.expand_dims(tensor, axis=1)

# Register custom Lambda function for deserialization
get_custom_objects().update({'expand_dims_axis1': expand_dims_axis1})

# ----- Load class map -----
@st.cache_data
def load_class_map():
    with open(CLASS_MAP_PATH, "rb") as f:
        class_map = pickle.load(f)
    return class_map

# ----- Load Models -----
@st.cache_resource
def load_models():
    feature_model = load_model(MODEL_PATH, compile=False, custom_objects={'expand_dims_axis1': expand_dims_axis1})
    svm_model = joblib.load(SVM_PATH)
    class_map = load_class_map()
    return feature_model, svm_model, class_map

feature_model, svm_model, class_map = load_models()

def get_feature_extractor(model):
    return tf.keras.Model(inputs=model.input, outputs=model.get_layer('dense_128').output)

feature_extractor = get_feature_extractor(feature_model)

# ----- Preprocess uploaded image -----
def preprocess_image(pil_img, target_size=IMG_SIZE):
    image = pil_img.convert("L")                      # Convert to grayscale
    image = image.resize(target_size)                 # Resize to model input size
    image = np.array(image) / 255.0                   # Normalize pixels
    image = np.expand_dims(image, axis=-1)            # Add channel dimension (H,W,1)
    image = np.expand_dims(image, axis=0)             # Add batch dimension (1,H,W,1)
    return image.astype(np.float32)

# ----- Feature extraction from CNN+RNN model -----
def extract_features(image_array):
    features = feature_extractor.predict(image_array)
    return features

# ----- Streamlit UI -----
st.title("🤟 Gujarati Sign Language Recognition - Hybrid Model")
st.markdown(
    """
    Upload a hand gesture image to classify using our hybrid CNN+RNN+Attention + SVM model.
    """
)

uploaded_image = st.file_uploader("Choose an image (jpg, jpeg, png)...")

if uploaded_image is not None:
    image = Image.open(uploaded_image)

    # Two equal columns: left = uploaded image, right = prediction result
    col1, col2 = st.columns([1, 1])

    with col1:
        # Fix image size so it doesn’t zoom/stretch
        st.image(image, caption="📷 Uploaded Image", width=400)

    with col2:
        if st.button("🔍 Predict"):
            with st.spinner("Predicting..."):
                processed_img = preprocess_image(image)
                features = extract_features(processed_img)
                prediction = svm_model.predict(features)
                label_id = prediction[0]
                label = class_map.get(label_id, str(label_id))

            st.success("✅ Prediction Complete")
            st.markdown(f"### 🧠 Predicted Sign: {label}")

# Optional: Show all class labels in expandable section
with st.expander("Show Class Mapping"):
    st.json(class_map)
