import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DATA_FILE = "my_driving_data.npz"
BRAIN_FILE = "my_driver_brain.pt"
ACTION_NAMES = ["GAS", "GAS+LEFT", "GAS+RIGHT", "BRAKE", "COAST"]
EPOCHS = 250


class DriverNet(nn.Module):
    def __init__(self, in_features=9, num_actions=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions),
        )

    def forward(self, x):
        return self.net(x)


def class_weights(labels, num_classes=5):
    counts = np.bincount(labels, minlength=num_classes)
    weights = np.zeros(num_classes, dtype=np.float32)
    present = counts > 0
    weights[present] = 1.0 / np.sqrt(counts[present])
    weights /= np.mean(weights[present])
    return counts, weights


def train():
    if not os.path.exists(DATA_FILE):
        print(f"Missing {DATA_FILE}. Run record_me.py first.")
        return

    data = np.load(DATA_FILE)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)

    counts, weights = class_weights(y)
    print(f"Training on {len(X)} frames:")
    for name, count in zip(ACTION_NAMES, counts):
        print(f"  {name:10s}: {count}")

    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = DriverNet()
    loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(by)
            correct += (logits.argmax(dim=1) == by).sum().item()

        if epoch % 50 == 0:
            avg_loss = total_loss / len(dataset)
            acc = 100.0 * correct / len(dataset)
            print(f"Epoch {epoch:3d}/{EPOCHS} | loss {avg_loss:.4f} | acc {acc:.1f}%")

    torch.save(model.state_dict(), BRAIN_FILE)
    print(f"Saved weights to {BRAIN_FILE}")


if __name__ == "__main__":
    train()
