# Environmental Sound Classification

An audio classification project that identifies environmental
sounds using machine learning and audio signal processing.

The application supports three sound categories:

- Dog Bark
- Car Horn
- Rain

## Technologies Used

- Python
- NumPy
- Librosa
- PyTorch
- Scikit-learn
- Matplotlib
- Streamlit

## Dataset

The project uses a subset of the ESC-50 dataset containing
120 audio clips across three sound categories.

| Category | Audio Clips |
|----------|-------------|
| Dog Bark | 40 |
| Car Horn | 40 |
| Rain | 40 |
| Total | 120 |

## Dataset Split

| Dataset | Samples |
|---------|---------|
| Training | 72 |
| Validation | 24 |
| Testing | 24 |

## Audio Preprocessing

- Converted audio recordings to mono.
- Resampled audio to 22,050 Hz.
- Extracted 64-band log-Mel spectrograms.
- Generated acoustic features from frequency distributions,
  spectral contrast and temporal variations.

## Model Development

Developed a Convolutional Neural Network (CNN) as a baseline
using PyTorch.

Evaluated an alternative acoustic feature classifier using
standardized features and Logistic Regression.

Compared model performance and investigated misclassified
audio samples to improve classification.

## Model Performance

| Model | Correct Predictions | Accuracy |
|-------|---------------------|----------|
| Baseline CNN | 20/24 | 83.33% |
| Initial Acoustic Classifier | 23/24 | 95.83% |
| Updated Acoustic Classifier | 24/24 | 100.00% |

The updated classifier correctly classified all 24 clips
in the existing test split. Since test errors were reviewed
during development, independent evaluation on new recordings
is needed to estimate generalization performance.

## Confusion Matrix

![Updated Confusion Matrix](v3_current/confusion_matrix_updated.png)

## Mel Spectrograms

### Dog Bark

![Dog Spectrogram](dog_spectrogram.png)

### Car Horn

![Car Horn Spectrogram](car_horn_spectrogram.png)

### Rain

![Rain Spectrogram](rain_spectrogram.png)

## Streamlit Application

The application allows users to:

- Upload WAV audio files.
- Play uploaded recordings.
- Predict the sound category.
- View classification scores for each category.

## Installation

Create a virtual environment:

```powershell
py -3.10 -m venv .venv
```

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run v3_current/app_candidate.py
```

## Future Improvements

- Expand the number of sound categories.
- Evaluate performance on independent recordings.
- Explore audio augmentation techniques.
- Improve robustness to background noise.

## Dataset Reference

ESC-50 Environmental Sound Classification Dataset

https://github.com/karolpiczak/ESC-50