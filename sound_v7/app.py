from io import BytesIO
import numpy as np
import streamlit as st
from features import HERE, DISPLAY, extract
from train import scores, classify

st.set_page_config(page_title="Sound classifier · V7")
st.title("Environmental Sound Classification")
st.caption("V7 · Dog bark, car horn, rain or other · First five seconds")
clip = st.file_uploader("Choose a WAV recording", type=["wav"])
if clip:
    raw = clip.getvalue()
    st.audio(raw,format="audio/wav")
    try:
        x = extract(BytesIO(raw))
    except (ValueError,RuntimeError,OSError,EOFError):
        st.error("Choose a readable WAV file.")
        st.stop()
    if x is None:
        st.warning("No usable sound detected.")
    else:
        with np.load(HERE/"model.npz") as model:
            index = classify(*scores(x[None,:], model), model["ratio"], model["minimum"])[0]
        st.subheader(f"Predicted sound: {DISPLAY[index]}")
        st.caption("Other includes 47 training categories. New sounds can still be misclassified.")
