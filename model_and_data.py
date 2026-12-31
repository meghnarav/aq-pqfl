"""
Lightweight Edge IoT & MNIST Models with Non-IID Dirichlet Federated Dataset Partitioning.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from prepare_nbaiot import CLASSES as NBAIOT_CLASSES

DATASETS = ("mnist", "nbaiot", "synthetic")


def default_clients(dataset: str) -> int:
    """N-BaIoT has exactly one client for each of its 9 devices."""
    return 9 if dataset == "nbaiot" else 8


class EdgeIoTClassifier(nn.Module):
    """Compact MLP sized for edge devices: 9 KB of float32 weights for synthetic data, 27 KB for N-BaIoT."""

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


class MNISTClassifier(nn.Module):
    """Compact MLP for MNIST suitable for fast CPU federated simulation (~206 KB float32 weights)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def dirichlet_partition(
    targets: np.ndarray,
    num_clients: int,
    alpha: float = 0.5,
    min_size: int = 10,
    seed: int = 42,
) -> list[np.ndarray]:
    """
    Partitions dataset indices across `num_clients` using a symmetric Dirichlet
    distribution Dir(alpha) over class labels.

    Smaller `alpha` produces stronger non-IID label skew across clients;
    larger `alpha` approaches an IID split.
    """
    if alpha <= 0:
        raise ValueError(f"Dirichlet alpha must be > 0, got {alpha}")
    if num_clients < 1:
        raise ValueError(f"num_clients must be >= 1, got {num_clients}")

    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    num_samples = len(targets)
    classes = np.unique(targets)
    effective_min_size = min(min_size, max(1, num_samples // (num_clients * 2)))
    max_per_client = num_samples / num_clients

    client_indices: list[list[int]] = [[] for _ in range(num_clients)]
    for _ in range(100):
        candidate: list[list[int]] = [[] for _ in range(num_clients)]
        for c in classes:
            idx_c = np.where(targets == c)[0].copy()
            rng.shuffle(idx_c)
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))

            # Mild balancing so client sizes don't collapse while keeping label skew sharp.
            capacity_mask = np.array(
                [len(candidate[cid]) < max_per_client for cid in range(num_clients)],
                dtype=np.float64,
            )
            masked = proportions * capacity_mask
            if masked.sum() <= 0:
                masked = proportions
            proportions = masked / masked.sum()

            split_points = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            for cid, chunk in enumerate(np.split(idx_c, split_points)):
                candidate[cid].extend(chunk.tolist())

        if min(len(idxs) for idxs in candidate) >= effective_min_size:
            client_indices = candidate
            break
    else:
        client_indices = candidate

    result = []
    for idxs in client_indices:
        arr = np.array(idxs, dtype=np.int64)
        rng.shuffle(arr)
        result.append(arr)
    return result


def summarize_client_distributions(
    client_targets: list[np.ndarray], num_classes: int
) -> tuple[np.ndarray, dict]:
    """Computes per-client class count matrix and basic heterogeneity statistics."""
    counts = np.zeros((len(client_targets), num_classes), dtype=np.int64)
    for cid, y in enumerate(client_targets):
        c, n = np.unique(y, return_counts=True)
        counts[cid, c] = n

    totals = counts.sum(axis=1)
    safe_totals = np.maximum(totals, 1)
    props = counts / safe_totals[:, None]
    uniform = np.full(num_classes, 1.0 / num_classes)

    # Mean total variation distance from uniform class distribution (0 = uniform, ~1 = single-class)
    tv_distances = 0.5 * np.abs(props - uniform).sum(axis=1)
    dominant_shares = props.max(axis=1) * 100.0
    classes_present = (counts > 0).sum(axis=1)

    stats = {
        "total_train_samples": int(totals.sum()),
        "min_client_samples": int(totals.min()),
        "max_client_samples": int(totals.max()),
        "mean_classes_per_client": float(classes_present.mean()),
        "min_dominant_share_pct": float(dominant_shares.min()),
        "max_dominant_share_pct": float(dominant_shares.max()),
        "mean_tv_from_uniform": float(tv_distances.mean()),
    }
    return counts, stats


def print_distribution_summary(
    dataset_name: str,
    split: str,
    counts: np.ndarray,
    stats: dict,
    test_samples: int,
):
    """Prints a readable per-client label distribution table and heterogeneity metrics."""
    num_clients, num_classes = counts.shape
    print(
        f"\nDataset: {dataset_name.upper()} | Split: {split} | "
        f"Train samples={stats['total_train_samples']} | Test samples={test_samples}"
    )
    print(
        f"Heterogeneity: client size [{stats['min_client_samples']}, {stats['max_client_samples']}] | "
        f"mean classes/client={stats['mean_classes_per_client']:.2f}/{num_classes} | "
        f"dominant class share=[{stats['min_dominant_share_pct']:.1f}%, {stats['max_dominant_share_pct']:.1f}%] | "
        f"mean TV from uniform={stats['mean_tv_from_uniform']:.3f}"
    )

    header = f"{'Client':<8} | {'Total':>5} | " + " ".join(f"{'C'+str(c):>4}" for c in range(num_classes))
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for cid in range(num_clients):
        row_vals = " ".join(f"{counts[cid, c]:>4d}" for c in range(num_classes))
        print(f"C{cid:<7d} | {counts[cid].sum():>5d} | {row_vals}")
    print("-" * len(header))


def _stratified_subset_indices(targets: np.ndarray, max_samples: int, seed: int = 42) -> np.ndarray:
    """Selects a balanced stratified subset of `max_samples` indices."""
    rng = np.random.default_rng(seed)
    classes = np.unique(targets)
    per_class = max_samples // len(classes)
    remainder = max_samples % len(classes)

    selected = []
    for i, c in enumerate(classes):
        idx_c = np.where(targets == c)[0].copy()
        rng.shuffle(idx_c)
        take = per_class + (1 if i < remainder else 0)
        selected.extend(idx_c[:take].tolist())

    arr = np.array(selected, dtype=np.int64)
    rng.shuffle(arr)
    return arr


@lru_cache(maxsize=1)
def _load_mnist(data_dir: str) -> tuple[torch.Tensor, ...]:
    """Normalized MNIST as in-memory tensors, loaded once per process."""
    out = []
    for train in (True, False):
        ds = datasets.MNIST(root=data_dir, train=train, download=True)
        images = ((ds.data.float() / 255 - 0.1307) / 0.3081).unsqueeze(1)
        out += [images, ds.targets]
    return tuple(out)


def _client_loader(images: torch.Tensor, labels: torch.Tensor, batch_size: int) -> DataLoader:
    """Loader with its own generator, so `train_local_client` can seed its shuffling."""
    return DataLoader(
        TensorDataset(images, labels), batch_size=batch_size, shuffle=True, generator=torch.Generator()
    )


def create_non_iid_mnist_datasets(
    num_clients: int = 8,
    alpha: float = 0.5,
    max_train_samples: int | None = None,
    batch_size: int = 32,
    data_dir: str = "data",
    seed: int = 42,
):
    """
    Downloads MNIST via torchvision (cached in `data_dir`) and partitions training data
    across clients using a non-IID Dirichlet(alpha) split. Uses all 60,000 training
    images unless `max_train_samples` asks for a class-balanced subset.
    """
    train_x, train_y, test_x, test_y = _load_mnist(data_dir)

    all_targets = train_y.numpy()
    if max_train_samples is not None and max_train_samples < len(all_targets):
        subset_idx = _stratified_subset_indices(all_targets, max_train_samples, seed=seed)
        sub_targets = all_targets[subset_idx]
        local_partitions = dirichlet_partition(sub_targets, num_clients=num_clients, alpha=alpha, seed=seed)
        partitions = [subset_idx[p] for p in local_partitions]
    else:
        partitions = dirichlet_partition(all_targets, num_clients=num_clients, alpha=alpha, seed=seed)

    client_loaders = []
    client_targets = []
    for idxs in partitions:
        client_loaders.append(_client_loader(train_x[idxs], train_y[idxs], batch_size))
        client_targets.append(all_targets[idxs])

    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=1000, shuffle=False)
    counts, stats = summarize_client_distributions(client_targets, num_classes=10)
    return client_loaders, test_loader, counts, stats, len(test_y)


def create_non_iid_iot_datasets(
    num_clients: int = 10,
    samples_per_client: int = 250,
    input_dim: int = 20,
    num_classes: int = 4,
    alpha: float = 0.5,
    seed: int = 42,
):
    """
    Generates synthetic multi-class IoT telemetry & intrusion signatures with non-IID
    Dirichlet(alpha) client skew, plus a balanced global held-out test loader.
    """
    rng = np.random.default_rng(seed)
    class_centers = rng.normal(0, 1.8, size=(num_classes, input_dim)).astype(np.float32)

    total_train = num_clients * samples_per_client
    y_all = rng.integers(0, num_classes, size=total_train)
    X_all = class_centers[y_all] + rng.normal(0, 0.85, size=(total_train, input_dim)).astype(np.float32)

    partitions = dirichlet_partition(y_all, num_clients=num_clients, alpha=alpha, seed=seed)

    client_loaders = []
    client_targets = []
    for idxs in partitions:
        X_c = X_all[idxs]
        y_c = y_all[idxs]
        client_loaders.append(_client_loader(torch.from_numpy(X_c), torch.from_numpy(y_c).long(), 32))
        client_targets.append(y_c)

    y_test = rng.integers(0, num_classes, size=600)
    X_test = class_centers[y_test] + rng.normal(0, 0.85, size=(600, input_dim)).astype(np.float32)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test).long()), batch_size=64)

    counts, stats = summarize_client_distributions(client_targets, num_classes=num_classes)
    return client_loaders, test_loader, counts, stats, len(y_test)


@lru_cache(maxsize=1)
def _load_nbaiot(sample_dir: str) -> dict[str, np.ndarray]:
    path = Path(sample_dir) / "sample.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python prepare_nbaiot.py` first (downloads 1.8 GB).")
    with np.load(path) as data:
        return dict(data)


def create_nbaiot_datasets(
    num_clients: int = 9,
    samples_per_group: int = 1000,
    max_train_samples: int | None = None,
    batch_size: int = 32,
    sample_dir: str = "data/nbaiot",
    seed: int = 42,
):
    """
    Real IoT botnet traffic from `prepare_nbaiot.py`, with one client per physical device, so
    the differences between clients are not simulated. `seed` picks `samples_per_group`
    training rows per device and class; the later-in-time test rows are always the same.
    Features are standardized with training statistics pooled over all devices.
    """
    data = _load_nbaiot(sample_dir)
    devices = np.unique(data["train_device"])
    if num_clients != len(devices):
        raise ValueError(f"N-BaIoT has one client per device: use {len(devices)} clients, not {num_clients}")
    num_classes = int(data["train_y"].max()) + 1
    groups = [
        (d, np.flatnonzero((data["train_device"] == d) & (data["train_y"] == c)))
        for d in devices for c in range(num_classes)
    ]
    groups = [(d, idx) for d, idx in groups if len(idx)]
    if max_train_samples is not None:
        samples_per_group = min(samples_per_group, max(1, max_train_samples // len(groups)))
    rng = np.random.default_rng(seed)
    picks = [(d, rng.choice(idx, min(samples_per_group, len(idx)), replace=False)) for d, idx in groups]
    partitions = [np.concatenate([idx for owner, idx in picks if owner == d]) for d in devices]

    chosen = data["train_x"][np.concatenate(partitions)].astype(np.float64)
    mean, std = chosen.mean(axis=0), np.maximum(chosen.std(axis=0), 1e-6)

    def tensors(x, y):
        return torch.from_numpy(((x - mean) / std).astype(np.float32)), torch.from_numpy(y).long()

    client_loaders = [_client_loader(*tensors(data["train_x"][p], data["train_y"][p]), batch_size) for p in partitions]
    test_loader = DataLoader(TensorDataset(*tensors(data["test_x"], data["test_y"])), batch_size=1000)
    counts, stats = summarize_client_distributions([data["train_y"][p] for p in partitions], num_classes=num_classes)
    return client_loaders, test_loader, counts, stats, len(data["test_y"])


def load_federated_dataset(
    dataset: str = "mnist",
    num_clients: int = 8,
    alpha: float = 0.5,
    seed: int = 42,
    max_train_samples: int | None = None,
):
    """Unified factory returning model constructor, client/test loaders, and split metadata."""
    if dataset == "mnist":
        client_loaders, test_loader, counts, stats, test_samples = create_non_iid_mnist_datasets(
            num_clients=num_clients, alpha=alpha, seed=seed, max_train_samples=max_train_samples
        )
        return {
            "name": "mnist",
            "split": f"Dirichlet α={alpha}",
            "class_names": [str(c) for c in range(10)],
            "model_fn": lambda: MNISTClassifier(num_classes=10),
            "client_loaders": client_loaders,
            "test_loader": test_loader,
            "counts": counts,
            "stats": stats,
            "test_samples": test_samples,
            "local_epochs": 1,
            "lr": 0.05,
        }
    if dataset == "synthetic":
        client_loaders, test_loader, counts, stats, test_samples = create_non_iid_iot_datasets(
            num_clients=num_clients, alpha=alpha, seed=seed
        )
        return {
            "name": "synthetic",
            "split": f"Dirichlet α={alpha}",
            "class_names": [str(c) for c in range(4)],
            "model_fn": EdgeIoTClassifier,
            "client_loaders": client_loaders,
            "test_loader": test_loader,
            "counts": counts,
            "stats": stats,
            "test_samples": test_samples,
            "local_epochs": 2,
            "lr": 0.03,
        }
    if dataset == "nbaiot":
        client_loaders, test_loader, counts, stats, test_samples = create_nbaiot_datasets(
            num_clients=num_clients, seed=seed, max_train_samples=max_train_samples
        )
        return {
            "name": "nbaiot",
            "split": "one client per device",
            "class_names": NBAIOT_CLASSES,
            "model_fn": lambda: EdgeIoTClassifier(input_dim=115, num_classes=len(NBAIOT_CLASSES)),
            "client_loaders": client_loaders,
            "test_loader": test_loader,
            "counts": counts,
            "stats": stats,
            "test_samples": test_samples,
            "local_epochs": 1,
            "lr": 0.05,
        }
    raise ValueError(f"Unsupported dataset: {dataset}. Choose from {', '.join(DATASETS)}.")
