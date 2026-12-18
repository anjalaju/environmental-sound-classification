from io import BytesIO

import streamlit as st
import torch

from predict_sound import prepare_audio
from train_model import MODEL_PATH, build_model


@st.cache_resource
def load_classifier():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    class_names = checkpoint.get("class_names", ["dog", "car_horn", "rain"])
    model = build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, class_names


st.set_page_config(page_title="Environmental Sound Classification")
st.title("Environmental Sound Classification")

uploaded_file = st.file_uploader(
    "Upload a WAV clip of a dog bark, car horn, or rain",
    type=["wav"],
    help="The model uses the first five seconds of the clip.",
)

if uploaded_file is not None:
    audio_bytes = uploaded_file.getvalue()

    try:
        features = prepare_audio(BytesIO(audio_bytes))
    except (ValueError, RuntimeError, OSError, EOFError):
        st.error("Could not read this audio clip. Please upload a valid WAV file.")
        st.stop()

    st.audio(audio_bytes, format="audio/wav")
    model, class_names = load_classifier()

    with torch.inference_mode():
        scores = torch.softmax(model(features), dim=1)[0]

    predicted_index = scores.argmax().item()
    st.subheader(f"Predicted sound: {class_names[predicted_index]}")

    st.write("Model scores")
    for name, score in zip(class_names, scores.tolist()):
        st.progress(score, text=f"{name}: {score:.1%}")