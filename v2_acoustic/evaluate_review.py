import numpy as np
from sklearn.metrics import confusion_matrix

from review_inference import load_review_model, predict_mel
from train_model import CLASS_NAMES, FEATURE_PATH


def main():
    model = load_review_model()
    with np.load(FEATURE_PATH) as data:
        mask = data["splits"] == "test"
        actual = data["categories"][mask]
        predicted = np.array([CLASS_NAMES[predict_mel(mel, model).argmax()]
                              for mel in data["features"][mask]])
        print(f"Correct: {sum(actual == predicted)}/{len(actual)}")
        print("Rows = actual, columns = predicted:", CLASS_NAMES)
        print(confusion_matrix(actual, predicted, labels=CLASS_NAMES))
        for index in np.flatnonzero(actual != predicted):
            print(data["filenames"][mask][index], actual[index], "->", predicted[index])


if __name__ == "__main__":
    main()
