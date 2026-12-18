from pathlib import Path
from tkinter import Tk, filedialog
import winsound

import librosa
import numpy as np
import torch

from train_model import MODEL_PATH, build_model


SAMPLE_RATE = 22050
CLIP_SECONDS = 5


def choose_audio_file():
    root = Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(
            parent=root,
            title="Choose a WAV clip to classify",
            filetypes=[("WAV audio files", "*.wav")],
        )
    finally:
        root.destroy()


def prepare_audio(file_path):
    audio, _ = librosa.load(
        file_path, sr=SAMPLE_RATE, mono=True, duration=CLIP_SECONDS
    )
    if audio.size == 0:
        raise ValueError("The selected audio file is empty.")

    audio = librosa.util.fix_length(audio, size=SAMPLE_RATE * CLIP_SECONDS)
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=1024,
        hop_length=256,
        n_mels=64,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    features = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(features).unsqueeze(0).unsqueeze(0)


def main():
    file_path = choose_audio_file()
    if not file_path:
        print("No file selected.")
        return

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    class_names = checkpoint.get("class_names", ["dog", "car_horn", "rain"])
    model = build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    features = prepare_audio(file_path)
    with torch.inference_mode():
        logits = model(features)
        scores = torch.softmax(logits, dim=1)[0]

    print(f"\nSelected clip: {Path(file_path).name}")
    print(f"Predicted sound: {class_names[scores.argmax().item()]}")
    print("\nModel scores:")
    for name, score in zip(class_names, scores):
        print(f"  {name}: {score.item():.1%}")

    try:
        winsound.PlaySound(file_path, winsound.SND_FILENAME | winsound.SND_NODEFAULT)
    except RuntimeError:
        print("Windows could not play this clip.")


if __name__ == "__main__":
    main()