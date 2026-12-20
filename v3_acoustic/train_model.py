from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_FOLDER = Path(__file__).resolve().parent
FEATURE_PATH = PROJECT_FOLDER / "audio_features.npz"
MODEL_PATH = PROJECT_FOLDER / "sound_classifier.pt"
CLASS_NAMES = ["dog", "car_horn", "rain"]


def build_model():
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveMaxPool2d((4, 1)),
        nn.Flatten(),
        nn.Dropout(0.2),
        nn.Linear(32 * 4, len(CLASS_NAMES)),
    )


def prepare_split(features, categories, splits, split_name):
    mask = splits == split_name
    # Convert log-mel values from [-80, 0] dB to [0, 1].
    scaled = np.clip((features[mask] + 80.0) / 80.0, 0.0, 1.0)
    inputs = torch.from_numpy(scaled).float().unsqueeze(1)
    labels = [CLASS_NAMES.index(name) for name in categories[mask]]
    return inputs, torch.tensor(labels, dtype=torch.long)


def main():
    torch.manual_seed(42)

    with np.load(FEATURE_PATH) as data:
        features = data["features"]
        categories = data["categories"]
        splits = data["splits"]

    train_x, train_y = prepare_split(features, categories, splits, "train")
    val_x, val_y = prepare_split(features, categories, splits, "validation")
    train_loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=8, shuffle=True
    )

    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()
    best_val_loss = float("inf")
    best_epoch = 0

    print(f"Training clips: {len(train_y)}")
    print(f"Validation clips: {len(val_y)}")

    for epoch in range(1, 31):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_function(model(inputs), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_scores = model(val_x)
            val_loss = loss_function(val_scores, val_y).item()
            correct = (val_scores.argmax(dim=1) == val_y).sum().item()

        print(
            f"Epoch {epoch:02d} | Validation loss: {val_loss:.4f} | "
            f"Correct: {correct}/{len(val_y)}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "epoch": epoch,
                    "validation_loss": val_loss,
                },
                MODEL_PATH,
            )

    print(f"Best epoch: {best_epoch}")
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()