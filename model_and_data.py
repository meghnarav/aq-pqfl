"""
Lightweight Edge IoT Anomaly Detection Model & Non-IID Federated Dataset Generator.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class EdgeIoTClassifier(nn.Module):
    """Compact MLP sized for microcontroller / edge gateway deployment (< 25 KB weights)."""

    def __init__(self, input_dim: int = 20, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def create_non_iid_iot_datasets(
    num_clients: int = 10, samples_per_client: int = 250, input_dim: int = 20, num_classes: int = 4, seed: int = 42
):
    """
    Generates synthetic multi-class IoT telemetry & intrusion signatures with non-IID client skew,
    plus a global held-out test loader.
    """
    rng = np.random.default_rng(seed)
    class_centers = rng.normal(0, 1.8, size=(num_classes, input_dim)).astype(np.float32)

    client_loaders = []
    for cid in range(num_clients):
        # Each client specializes in 2 primary traffic classes (non-IID distribution)
        dominant_classes = [cid % num_classes, (cid + 1) % num_classes]
        probs = np.array([0.05] * num_classes)
        for dc in dominant_classes:
            probs[dc] = 0.45
        probs /= probs.sum()

        y = rng.choice(num_classes, size=samples_per_client, p=probs)
        X = class_centers[y] + rng.normal(0, 0.85, size=(samples_per_client, input_dim)).astype(np.float32)

        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())
        client_loaders.append(DataLoader(ds, batch_size=32, shuffle=True))

    # Balanced global test set
    y_test = rng.integers(0, num_classes, size=600)
    X_test = class_centers[y_test] + rng.normal(0, 0.85, size=(600, input_dim)).astype(np.float32)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test).long()), batch_size=64)

    return client_loaders, test_loader
