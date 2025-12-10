import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# --- Load model ---
st.title("🍎 Fruit & Vegetable Image Classifier")
st.write("Upload an image to predict which fruit or vegetable it is!")

model = load_model("fruit_vegetable_model.h5")
st.success("✅ Model loaded successfully!")

# --- Recreate class labels from training directory ---
train_data = ImageDataGenerator(rescale=1./255)
train_set = train_data.flow_from_directory(
    "C:\\Users\\Aishwarya\\OneDrive\\Documents\\Classes\\PROJECT_FILES _CSV\\Mini_Project\\Proper_Project\\FRUIT & VEGETABLE\\train",
    target_size=(150,150),
    batch_size=32,
    class_mode='categorical'
)

class_labels = list(train_set.class_indices.keys())

# --- Upload image ---
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Save temporarily
    with open("temp_image.jpg", "wb") as f:
        f.write(uploaded_file.read())

    # Load and preprocess image
    img_path = "temp_image.jpg"
    img = load_img(img_path, target_size=(150,150))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    # Prediction
    prediction = model.predict(img_array)
    pred_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    predicted_label = class_labels[pred_index]

    # Display
    st.image(img_path, caption=f"🖼️ Uploaded Image", use_container_width=True)
    st.markdown(f"### 🔮 Prediction: **{predicted_label}**")
    st.markdown(f"### 🎯 Confidence: **{confidence:.2f}%**")
