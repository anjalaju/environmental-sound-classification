import numpy as np
import torch

from acoustic_model import combined_scores
from pathlib import Path
PARAMETERS = Path(__file__).with_name("acoustic_candidate.npz")
from train_model import CLASS_NAMES, MODEL_PATH, build_model


def load_review_model():
    with np.load(PARAMETERS) as archive:
        parameters = dict(archive)
    cnn = None
    if float(parameters["cnn_weight"]) > 0:
        cnn = build_model()
        checkpoint = torch.load(MODEL_PATH, weights_only=True, map_location="cpu")
        cnn.load_state_dict(checkpoint["model_state_dict"])
        cnn.eval()
    return parameters, cnn


def predict_mel(log_mel, model):
    parameters, cnn = model
    logits = np.zeros(len(CLASS_NAMES))
    if cnn is not None:
        scaled = np.clip((log_mel + 80) / 80, 0, 1).astype(np.float32)
        with torch.inference_mode():
            logits = cnn(torch.from_numpy(scaled)[None, None])[0].numpy()
    return combined_scores(log_mel, logits, parameters)


def prepare_mel(source):
    import librosa

    audio, _ = librosa.load(source, sr=22050, mono=True, duration=5)
    if not audio.size:
        raise ValueError("Empty recording")
    audio = librosa.util.fix_length(audio, size=110250)
    mel = librosa.feature.melspectrogram(y=audio, sr=22050, n_fft=1024,
                                         hop_length=256, n_mels=64)
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)
