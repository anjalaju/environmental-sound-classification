from pathlib import Path

import numpy as np

PARAMETERS = Path(__file__).with_name("acoustic_parameters.npz")


def describe(log_mel):
    """Summarize frequency patterns within the audible portion of one clip."""
    peak = log_mel.max(axis=0)
    active = log_mel[:, peak >= peak.max() - 30]
    spectrum = np.percentile(active, [25, 50, 90], axis=1)
    change = np.abs(np.diff(active, axis=1, prepend=active[:, :1]))
    spectral_contrast = active[1:-1] - (active[:-2] + active[2:]) / 2
    return np.concatenate([
        spectrum.ravel(), active.std(axis=1), change.mean(axis=1),
        np.percentile(spectral_contrast, 80, axis=1),
        np.percentile(peak, [10, 50, 90]),
    ])


def combined_scores(log_mel, cnn_logits, parameters):
    vector = (describe(log_mel) - parameters["center"]) / parameters["scale"]
    acoustic_logits = vector @ parameters["coef"].T + parameters["intercept"]
    weight = float(parameters["cnn_weight"])
    logits = weight * cnn_logits + (1 - weight) * acoustic_logits
    scores = np.exp(logits - logits.max())
    return scores / scores.sum()
