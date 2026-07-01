import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("mnist_cnn_model.h5")

st.title("🧠 MNIST Handwritten Digit Classifier")

st.write("Upload a handwritten digit image (0–9).")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")
    image = image.resize((28, 28))

    st.image(image, caption="Uploaded Image", width=200)

    img = np.array(image)

    # Invert colors (MNIST uses white digit on black background)
    img = 255 - img

    img = img / 255.0

    img = img.reshape(1, 28, 28, 1)

    prediction = model.predict(img)

    digit = np.argmax(prediction)

    confidence = np.max(prediction)

    st.success(f"Predicted Digit: {digit}")

    st.write(f"Confidence: {confidence * 100:.2f}%")