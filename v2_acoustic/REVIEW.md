# Environmental Sound Classification model review

Extract these files alongside the original train_model.py and audio_features.npz. Run the following commands from that folder in Windows PowerShell.

~~~powershell
.\.venv\Scripts\python.exe evaluate_review.py
.\.venv\Scripts\python.exe -m streamlit run app_review.py
~~~

The new classifier summarizes the active part of the log-mel spectrogram using frequency-band levels, changes over time and local spectral contrast. A regularized logistic regression was fitted on the 72 training clips. Model selection used the 24 validation clips, comparing four regularization settings and five blend weights with the original CNN. Validation selected the acoustic classifier alone (CNN weight 0). The saved parameters are ready to use. To reproduce model selection, run fit_acoustic.py with the original CNN checkpoint and saved features present.

| Split | Original | Updated |
| --- | ---: | ---: |
| Validation (used for selection) | 19/24 | 24/24 |
| Test (previously inspected) | 20/24 | 23/24 |

The updated test results were 7/8 dog barks, 8/8 car horns and 8/8 rain clips. All four previous errors were corrected. One previously correct dog clip, 5-9032-A-0.wav, was classified as rain. Scores were measured on the supplied saved features. Performance on new recordings requires separate testing.
