# Environmental Sound Classification

This project classifies environmental sounds from audio recordings. It includes a Streamlit app for trying the classifier and a series of experiments comparing neural networks with models trained on acoustic features.

## Latest version · V7

**[Start with the V7 guide](sound_v7/README.md)** to set up the classifier and run the Streamlit app. See [evaluation results](sound_v7/results.csv) for the V7 evaluation data.

| Task | V7 files |
| --- | --- |
| Install dependencies | [requirements.txt](sound_v7/requirements.txt) |
| Inspect audio features | [features.py](sound_v7/features.py) |
| Train the classifier | [train.py](sound_v7/train.py) |
| Explore the Streamlit interface | [app.py](sound_v7/app.py) |

## Earlier experiments · V1–V3

The original experiments compared three models on dog barks, car horns and rain. The dataset split, scores and confusion matrix below describe those experiments only.

### Technologies Used

- Python
- NumPy
- Librosa
- PyTorch
- Scikit-learn
- Matplotlib
- Streamlit

### Dataset

The original study used a subset of the ESC-50 dataset containing
120 audio clips across three sound categories.

| Category | Audio Clips |
|----------|-------------|
| Dog Bark | 40 |
| Car Horn | 40 |
| Rain | 40 |
| Total | 120 |

### Dataset Split

| Dataset | Samples |
|---------|---------|
| Training | 72 |
| Validation | 24 |
| Testing | 24 |

### Audio Preprocessing

- Converted audio recordings to mono.
- Resampled audio to 22,050 Hz.
- Extracted 64-band log-Mel spectrograms.
- Generated acoustic features from frequency distributions,
  spectral contrast and temporal variations.

### Model Development

Developed a Convolutional Neural Network (CNN) as a baseline
using PyTorch.

Evaluated an alternative acoustic feature classifier using
standardized features and Logistic Regression.

Compared model performance and investigated misclassified
audio samples to improve classification.

### Model Performance (V1–V3)

| Model | Correct Predictions | Accuracy |
|-------|---------------------|----------|
| Baseline CNN | 20/24 | 83.33% |
| Initial Acoustic Classifier | 23/24 | 95.83% |
| Updated Acoustic Classifier (V3) | 24/24 | 100.00% |

The updated classifier correctly classified all 24 clips
in the existing test split. Since test errors were reviewed
during development, independent evaluation on new recordings
is needed to estimate generalization performance.

### Confusion Matrix

![Updated Confusion Matrix](v3_current/confusion_matrix_updated.png)

### Mel Spectrograms

#### Dog Bark

![Dog Spectrogram](dog_spectrogram.png)

#### Car Horn

![Car Horn Spectrogram](car_horn_spectrogram.png)

#### Rain

![Rain Spectrogram](rain_spectrogram.png)

## Run the earlier V3 app

From the repository root, run the following commands in PowerShell. For V7, use the [V7 guide](sound_v7/README.md).

Create a virtual environment:

```powershell
py -3.10 -m venv .venv
```

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Launch the V3 app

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
