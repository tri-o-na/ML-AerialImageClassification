import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from cnn_model_def import SimpleCNN  # NOTE: must match the class used in src/train.py exactly

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "cnn_model.pt"
CLASSES_PATH = APP_DIR / "model" / "classes.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@st.cache_resource
def load_model():
    with open(CLASSES_PATH) as f:
        classes = json.load(f)

    model = SimpleCNN(num_classes=len(classes))
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model, classes


def preprocess(image: Image.Image, image_size: int = 224):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return transform(image.convert("RGB")).unsqueeze(0)


st.title("Aerial Scene Classifier (Team 27)")
st.write("Classes: oil_gas_field, oil_well, solar_panel, storage_tank")

model, classes = load_model()

uploaded_file = st.file_uploader("Upload an aerial image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", use_container_width=True)

    input_tensor = preprocess(image)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]

    pred_idx = int(torch.argmax(probs))
    st.subheader(f"Prediction: {classes[pred_idx]}")
    st.write(f"Confidence: {probs[pred_idx]:.2%}")

    st.write("All class probabilities:")
    for cls, prob in sorted(zip(classes, probs.tolist()), key=lambda x: -x[1]):
        st.write(f"- {cls}: {prob:.2%}")
