"""Fit a regularized acoustic classifier and select its CNN blend on validation clips."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from acoustic_model import PARAMETERS, describe


def fit(data, cnn_logits, class_names):
    train = data["splits"] == "train"
    val = data["splits"] == "validation"
    classes = list(class_names)
    labels = np.array([classes.index(name) for name in data["categories"]])
    x = np.stack([describe(mel) for mel in data["features"]])
    scaler = StandardScaler().fit(x[train])
    x = scaler.transform(x)
    best = None
    for penalty in (0.01, 0.1, 1.0, 10.0):
        model = LogisticRegression(C=penalty, max_iter=2000).fit(x[train], labels[train])
        acoustic = model.decision_function(x[val])
        for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
            logits = weight * cnn_logits[val] + (1 - weight) * acoustic
            scores = np.exp(logits - logits.max(axis=1, keepdims=True))
            scores /= scores.sum(axis=1, keepdims=True)
            key = (np.sum(scores.argmax(axis=1) != labels[val]), log_loss(labels[val], scores))
            if best is None or key < best:
                best = key
                np.savez(PARAMETERS, center=scaler.mean_, scale=scaler.scale_,
                         coef=model.coef_, intercept=model.intercept_, cnn_weight=weight)
    print("Validation errors and log loss:", best)


if __name__ == "__main__":
    import torch
    from train_model import CLASS_NAMES, FEATURE_PATH, MODEL_PATH, build_model

    model = build_model()
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True, map_location="cpu")["model_state_dict"])
    model.eval()
    with np.load(FEATURE_PATH) as data, torch.inference_mode():
        inputs = torch.from_numpy(np.clip((data["features"] + 80) / 80, 0, 1)).unsqueeze(1)
        fit(data, model(inputs).numpy(), CLASS_NAMES)
