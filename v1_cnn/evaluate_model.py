import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from train_model import (
    CLASS_NAMES,
    FEATURE_PATH,
    MODEL_PATH,
    build_model,
    prepare_split,
)


def main():
    with np.load(FEATURE_PATH) as data:
        splits = data["splits"]
        test_inputs, test_labels = prepare_split(
            data["features"], data["categories"], splits, "test"
        )
        filenames = data["filenames"][splits == "test"]

    total = len(test_labels)
    if total == 0:
        raise ValueError("No test clips found in audio_features.npz.")

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if checkpoint["class_names"] != CLASS_NAMES:
        raise ValueError("Class names do not match the saved model.")

    model = build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.inference_mode():
        predicted = model(test_inputs).argmax(dim=1).numpy()

    actual = test_labels.numpy()
    matrix = confusion_matrix(actual, predicted, labels=range(len(CLASS_NAMES)))
    correct = int(matrix.trace())

    print(f"Loaded model from epoch {checkpoint['epoch']}")
    print(f"Test clips: {total}")
    print("\nCorrect predictions by class:")
    for index, name in enumerate(CLASS_NAMES):
        print(f"  {name}: {matrix[index, index]}/{matrix[index].sum()}")

    print(f"\nTest accuracy: {correct / total:.2%} ({correct}/{total})")
    print(f"\nMisclassified clips: {total - correct}")
    for index in np.flatnonzero(actual != predicted):
        actual_name = CLASS_NAMES[actual[index]]
        predicted_name = CLASS_NAMES[predicted[index]]
        print(f"  {filenames[index]} | Actual: {actual_name} | Predicted: {predicted_name}")

    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
    display.plot(cmap="Blues", values_format="d", colorbar=False)
    display.ax_.set_title("Environmental Sound Classification: Test Set")
    display.ax_.set_ylabel("Actual sound")
    display.ax_.set_xlabel("Predicted sound")

    output_path = MODEL_PATH.parent / "confusion_matrix.png"
    display.figure_.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(display.figure_)
    print(f"\nSaved confusion matrix: {output_path}")


if __name__ == "__main__":
    main()