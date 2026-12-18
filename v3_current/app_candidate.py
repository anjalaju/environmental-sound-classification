from io import BytesIO

import streamlit as st
from candidate_inference import load_review_model, predict_mel, prepare_mel

from train_model import CLASS_NAMES

load_classifier = st.cache_resource(load_review_model)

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
        features = prepare_mel(BytesIO(audio_bytes))
    except (ValueError, RuntimeError, OSError, EOFError):
        st.error("Could not read this audio clip. Please upload a valid WAV file.")
        st.stop()

    st.audio(audio_bytes, format="audio/wav")
    scores = predict_mel(features, load_classifier())
    predicted_index = int(scores.argmax())
    st.subheader(f"Predicted sound: {CLASS_NAMES[predicted_index]}")

    st.write("Model scores")
    for name, score in zip(CLASS_NAMES, scores.tolist()):
        st.progress(score, text=f"{name}: {score:.1%}")
