import csv
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

project_folder = Path(__file__).resolve().parent
csv_path = project_folder / "selected_clips.csv"
category = "rain"

with csv_path.open(encoding="utf-8", newline="") as file:
    rows = csv.DictReader(file)
    clip = next(
        (
            row for row in rows
            if row["split"] == "train" and row["category"] == category
        ),
        None,
    )

if clip is None:
    raise SystemExit(f"No {category} training clip found in selected_clips.csv.")

print(f"Selected clip: {clip['filename']}")
audio, sample_rate = librosa.load(clip["audio_path"], sr=22050, mono=True)

hop_length = 256
mel_power = librosa.feature.melspectrogram(
    y=audio,
    sr=sample_rate,
    n_fft=1024,
    hop_length=hop_length,
    n_mels=64,
)
mel_db = librosa.power_to_db(mel_power, ref=np.max)

fig, ax = plt.subplots(figsize=(9, 4))
image = librosa.display.specshow(
    mel_db,
    sr=sample_rate,
    hop_length=hop_length,
    x_axis="time",
    y_axis="mel",
    cmap="magma",
    ax=ax,
)

title = category.replace("_", " ").capitalize()
ax.set_title(f"{title} | {clip['filename']}")
fig.colorbar(image, ax=ax, label="Power relative to peak (dB)")
fig.tight_layout()

output_path = project_folder / f"{category}_spectrogram.png"
fig.savefig(output_path, dpi=150)
print(f"Saved: {output_path}")
plt.show()