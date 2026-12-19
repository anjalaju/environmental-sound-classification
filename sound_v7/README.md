# Environmental Sound Classification

V7 uses mel and MFCC features with kernel ridge regression to classify the first five seconds of a WAV as dog bark, car horn, rain or other. Other combines 47 ESC-50 categories. New sounds may be misclassified.

## Run locally

From this folder in a Python environment, run these commands.

    python -m pip install -r requirements.txt
    python -m streamlit run app.py --server.port 8504

The local ZIP includes model.npz. Git excludes this model because it contains standardized training features. For a source-only checkout, download [ESC-50](https://github.com/karolpiczak/ESC-50), review its licensing terms, and rebuild before launching the app.

    python train.py "path/to/ESC-50/audio"

Rebuilding replaces model.npz and results.csv. The included results came from the original cached features. Feature extraction can vary with library versions.

## Evaluation

Folds 1–4 provided 1,600 training clips and out-of-fold threshold selection. On the reused fold 5 benchmark V7 correctly classified 385/400 clips. Dog false positives fell from 12 to 6 compared with V6. Dog recall was 7/8 and precision was 7/13. Fold 5 informed development, so these results may overestimate performance on new data.

Five separate manual checks matched expectations for barking, a horn, rain, speech and clapping. These checks are too small to estimate accuracy.
