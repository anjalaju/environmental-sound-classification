import csv
from collections import Counter
from pathlib import Path

import librosa
import numpy as np


project_folder = Path(__file__).resolve().parent
csv_path = project_folder / "selected_clips.csv"
output_path = project_folder / "audio_features.npz"
sample_rate = 22050
clip_seconds = 5


def find_audio_path(row):
    # The CSV may contain both a short filename and a full audio path.
    for value in row.values():
        value = (value or "").strip()
        if value.lower().endswith(".wav"):
            path = project_folder / value
            if path.is_file():
                return path

    raise FileNotFoundError(f"Could not locate the WAV file for this row: {row}")


def extract_features(audio_path):
    audio, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    audio = librosa.util.fix_length(audio, size=sample_rate * clip_seconds)

    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=1024,
        hop_length=256,
        n_mels=64,
    )
    return librosa.power_to_db(mel_power, ref=np.max).astype(np.float32)


with csv_path.open(encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise ValueError("selected_clips.csv contains no clips.")

features = []
categories = []
splits = []
filenames = []

for index, row in enumerate(rows, start=1):
    audio_path = find_audio_path(row)
    features.append(extract_features(audio_path))
    categories.append(row["category"].strip())
    splits.append(row["split"].strip())
    filenames.append(audio_path.name)

    if index % 10 == 0 or index == len(rows):
        print(f"Processed {index}/{len(rows)} clips", flush=True)

feature_array = np.stack(features)
np.savez_compressed(
    output_path,
    features=feature_array,
    categories=np.asarray(categories),
    splits=np.asarray(splits),
    filenames=np.asarray(filenames),
)

print(f"Feature shape: {feature_array.shape}")
for split, count in Counter(splits).items():
    print(f"{split}: {count}")
print(f"Saved: {output_path}")