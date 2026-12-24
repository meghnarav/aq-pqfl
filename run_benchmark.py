"""
Head-to-Head Benchmark Runner for AQ-PQFL Prototype.
Compares:
  1. Classical ECDH + Float32 (Quantum-Vulnerable Baseline)
  2. Naive Per-Round ML-KEM-768 + Float32 (Unoptimized PQC Baseline)
  3. Proposed AQ-PQFL (Session-Cached ML-KEM-768 + AES-256-GCM + Top-K + INT8)
"""

import argparse
import copy
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from model_and_data import load_federated_dataset, print_distribution_summary
from pqc_crypto import PQCSessionManager, ClassicalECDHManager
from compression import (
    compress_gradients,
    decompress_gradients,
    serialize_raw_gradients,
    profile_iot_radio,
)


def train_local_client(global_model, loader, epochs: int = 1, lr: float = 0.05):
    local_model = copy.deepcopy(global_model)
    local_model.train()
    optimizer = torch.optim.SGD(local_model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            out = local_model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

    global_state = global_model.state_dict()
    local_state = local_model.state_dict()
    delta = {k: local_state[k] - global_state[k] for k in global_state}
    return delta


def evaluate_global(model, test_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for bx, by in test_loader:
            preds = model(bx).argmax(dim=1)
            correct += (preds == by).sum().item()
            total += by.size(0)
    return (correct / total) * 100.0


def run_experiment(
    mode: str,
    dataset: str = "mnist",
    alpha: float = 0.5,
    num_clients: int = 8,
    num_rounds: int = 15,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load_federated_dataset(
        dataset=dataset, num_clients=num_clients, alpha=alpha, seed=seed
    )
    client_loaders = data["client_loaders"]
    test_loader = data["test_loader"]
    client_weights = np.array([len(loader.dataset) for loader in client_loaders], dtype=np.float64)
    client_weights /= client_weights.sum()
    global_model = data["model_fn"]()

    if mode == "classical_ecdh":
        crypto_agents = [ClassicalECDHManager() for _ in range(num_clients)]
    elif mode == "naive_pqc":
        crypto_agents = [PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=1) for _ in range(num_clients)]
    elif mode == "aq_pqfl":
        crypto_agents = [PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=5) for _ in range(num_clients)]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    history = {
        "round": [],
        "accuracy": [],
        "wire_bytes": [],
        "mtu_fragments": [],
        "energy_mj": [],
        "air_latency_ms": [],
    }

    for rnd in range(1, num_rounds + 1):
        round_deltas = []
        total_wire_bytes = 0
        total_fragments = 0
        total_energy_mj = 0.0
        total_latency_ms = 0.0

        for cid in range(num_clients):
            delta = train_local_client(
                global_model,
                client_loaders[cid],
                epochs=data["local_epochs"],
                lr=data["lr"],
            )

            if mode == "aq_pqfl":
                payload = compress_gradients(delta, top_k_ratio=0.20, quantize_int8=True)
                crypto_res = crypto_agents[cid].encrypt_payload(payload)
                decrypted_blob = crypto_agents[cid].decrypt_payload(crypto_res["packet_bytes"])
                recovered_delta = decompress_gradients(decrypted_blob)
            elif mode == "naive_pqc":
                payload = serialize_raw_gradients(delta)
                crypto_res = crypto_agents[cid].encrypt_payload(payload, force_rekey=True)
                recovered_delta = delta
            else:  # classical_ecdh
                payload = serialize_raw_gradients(delta)
                crypto_res = crypto_agents[cid].encrypt_payload(payload)
                recovered_delta = delta

            radio = profile_iot_radio(crypto_res["total_wire_bytes"], mtu_bytes=127)

            total_wire_bytes += crypto_res["total_wire_bytes"]
            total_fragments += radio["mtu_fragments"]
            total_energy_mj += radio["radio_energy_mj"]
            total_latency_ms += radio["air_latency_ms"] + crypto_res["crypto_ms"]
            round_deltas.append(recovered_delta)

        # Sample-weighted FedAvg aggregation (handles unequal Dirichlet client sizes)
        new_state = global_model.state_dict()
        for k in new_state:
            avg_delta = sum(
                float(client_weights[cid]) * round_deltas[cid][k]
                for cid in range(num_clients)
            )
            new_state[k] = new_state[k] + avg_delta
        global_model.load_state_dict(new_state)

        acc = evaluate_global(global_model, test_loader)
        history["round"].append(rnd)
        history["accuracy"].append(round(acc, 2))
        history["wire_bytes"].append(total_wire_bytes)
        history["mtu_fragments"].append(total_fragments)
        history["energy_mj"].append(round(total_energy_mj, 2))
        history["air_latency_ms"].append(round(total_latency_ms, 2))

    return history


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL Federated Learning Benchmark")
    parser.add_argument(
        "--dataset",
        type=str,
        default="mnist",
        choices=["mnist", "synthetic"],
        help="Dataset to benchmark (default: mnist)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Dirichlet concentration parameter for non-IID client splits (default: 0.5)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=15,
        help="Number of federated training rounds (default: 15)",
    )
    parser.add_argument(
        "--clients",
        type=int,
        default=8,
        help="Number of federated clients (default: 8)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Load once up front to download (if needed) and display client heterogeneity summary
    preview = load_federated_dataset(
        dataset=args.dataset, num_clients=args.clients, alpha=args.alpha, seed=42
    )
    print_distribution_summary(
        dataset_name=preview["name"],
        alpha=args.alpha,
        counts=preview["counts"],
        stats=preview["stats"],
        test_samples=preview["test_samples"],
    )

    modes = {
        "classical_ecdh": "Classical ECDH + Float32 (Quantum-Vulnerable)",
        "naive_pqc": "Naive Per-Round ML-KEM-768 + Float32",
        "aq_pqfl": "Proposed AQ-PQFL (Cached ML-KEM + Top-K + INT8)",
    }

    results = {}
    for key, label in modes.items():
        print(f"\nRunning simulation: {label}...")
        results[key] = run_experiment(
            key,
            dataset=args.dataset,
            alpha=args.alpha,
            num_clients=args.clients,
            num_rounds=args.rounds,
        )

    # Save CSV Summary
    with open("benchmark_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Architecture", "Final Accuracy (%)", "Total Wire Data (KB)", "Total 127B MTU Fragments", "Total Radio Energy (mJ)"])
        for key, label in modes.items():
            h = results[key]
            writer.writerow([
                label,
                h["accuracy"][-1],
                round(sum(h["wire_bytes"]) / 1024.0, 2),
                sum(h["mtu_fragments"]),
                round(sum(h["energy_mj"]), 2),
            ])

    # Print Terminal Summary Table
    print("\n" + "=" * 92)
    print(f"{'Architecture':<46} | {'Acc (%)':>7} | {'Data (KB)':>9} | {'Fragments':>9} | {'Energy (mJ)':>11}")
    print("-" * 92)
    for key, label in modes.items():
        h = results[key]
        print(
            f"{label:<46} | {h['accuracy'][-1]:>7.2f} | "
            f"{sum(h['wire_bytes'])/1024.0:>9.2f} | {sum(h['mtu_fragments']):>9d} | {sum(h['energy_mj']):>11.2f}"
        )
    print("=" * 92)

    # Generate Comparison Plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    colors = {"classical_ecdh": "#64748b", "naive_pqc": "#dc2626", "aq_pqfl": "#0d9488"}

    for key, label in modes.items():
        h = results[key]
        axes[0].plot(h["round"], h["accuracy"], marker="o", label=key, color=colors[key])
        axes[1].plot(h["round"], np.cumsum(h["mtu_fragments"]), marker="s", label=key, color=colors[key])
        axes[2].plot(h["round"], np.cumsum(h["energy_mj"]), marker="^", label=key, color=colors[key])

    axes[0].set_title("Global Model Accuracy (%)")
    axes[0].set_xlabel("Federated Round")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Cumulative 127B MTU Fragments")
    axes[1].set_xlabel("Federated Round")
    axes[1].set_ylabel("6LoWPAN Frames Sent")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("Cumulative IoT Radio Energy (mJ)")
    axes[2].set_xlabel("Federated Round")
    axes[2].set_ylabel("Energy Consumed (mJ)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper left", fontsize=8)

    fig.suptitle(
        f"AQ-PQFL Benchmark — {args.dataset.upper()} (Dirichlet α={args.alpha}, "
        f"{args.clients} clients, {args.rounds} rounds)",
        fontsize=12,
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig("benchmark_results.png", dpi=200, bbox_inches="tight")
    print("Saved plots to benchmark_results.png and metrics to benchmark_summary.csv")


if __name__ == "__main__":
    main()
