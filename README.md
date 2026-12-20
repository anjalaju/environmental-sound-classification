# Environmental Sound Classification

## Latest version · V7

Upload a WAV file to the Streamlit app to classify its first five seconds as **dog bark**, **car horn**, **rain** or **other**. V7 uses mel and MFCC features with kernel ridge regression.

[Start with the V7 guide](sound_v7/README.md) · [Evaluation results](sound_v7/results.csv)

### Launch the V7 app

Run the commands below in PowerShell from the repository root (the folder containing `sound_v7`). If you already have the dependencies and `sound_v7/model.npz`, skip to **Step 3**.

**1. Install the V7 dependencies.** Skip the first command if you already have a working `.venv`.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r sound_v7/requirements.txt
```

**2. Train the model if it is missing.** GitHub does not include `sound_v7/model.npz`. Download and extract [ESC-50](https://github.com/karolpiczak/ESC-50), review its license and replace the example path with the full path to your extracted `audio` folder. Training writes `model.npz` and replaces `results.csv` in `sound_v7`.

```powershell
.\.venv\Scripts\python.exe sound_v7/train.py "C:\Datasets\ESC-50\audio"
```

**3. Start Streamlit.**

```powershell
.\.venv\Scripts\python.exe -m streamlit run sound_v7/app.py --server.port 8504
```

Open [http://localhost:8504](http://localhost:8504) if the browser does not open automatically.

### V7 source files

| Task | V7 files |
| --- | --- |
| Install dependencies | [requirements.txt](sound_v7/requirements.txt) |
| Inspect audio features | [features.py](sound_v7/features.py) |
| Train the classifier | [train.py](sound_v7/train.py) |
| Explore the Streamlit interface | [app.py](sound_v7/app.py) |

## Version History

- **V1:** Baseline CNN model using PyTorch and Mel spectrograms.
- **V2:** Initial acoustic feature-based classifier.
- **V3:** Improved acoustic feature-based classifier.
- **V4–V6:** These versions are not included as separate folders in this repository. V6 serves as the comparison baseline for evaluating the reduction in dog bark false positives.
- **V7:** Latest classifier using Mel and MFCC features with Kernel Ridge Regression, supporting four sound categories through an interactive Streamlit application.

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

![Updated Confusion Matrix]v3_acoustic(/confusion_matrix_updated.png)

### Mel Spectrograms

#### Dog Bark

![Dog Spectrogram](dog_spectrogram.png)

#### Car Horn

![Car Horn Spectrogram](car_horn_spectrogram.png)

#### Rain

![Rain Spectrogram](rain_spectrogram.png)

<details>
<summary>Earlier version · Launch the V3 app (optional)</summary>


From the repository root, run the following commands in PowerShell. For V7, use the [V7 guide](sound_v7/README.md).

Create a separate environment for V3.

```powershell
py -3.10 -m venv .venv-v3
```

Install the V3 dependencies.

```powershell
.\.venv-v3\Scripts\python.exe -m pip install -r requirements.txt
```

Start V3.

```powershell
.\.venv-v3\Scripts\python.exe -m streamlit run v3_acoustic/app_candidate.py
```

</details>

## Future Improvements

- Expand the number of sound categories.
- Evaluate performance on independent recordings.
- Explore audio augmentation techniques.
- Improve robustness to background noise.

## Dataset Reference

ESC-50 Environmental Sound Classification Dataset

https://github.com/karolpiczak/ESC-50
