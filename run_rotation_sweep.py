"""
Key-Rotation Interval Sweep Benchmark for Proposed AQ-PQFL
(Cached ML-KEM-768 + AES-256-GCM + Top-K Sparsification + INT8 Quantization).

Sweeps K in [1, 2, 5, 10, 20, "static"] and measures total wire data (KB),
127B MTU fragments, radio energy (mJ), crypto overhead %, and exposure window
(rounds protected by the same session key). Outputs rotation_sweep.csv and
rotation_sweep.png highlighting the Pareto elbow / optimal K.
"""

import argparse
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model_and_data import load_federated_dataset, print_distribution_summary
from pqc_crypto import PQCSessionManager
from compression import compress_gradients, decompress_gradients, profile_iot_radio
from run_benchmark import evaluate_global, train_local_client


ROTATION_INTERVALS: list[int | str] = [1, 2, 5, 10, 20, "static"]


def collect_compressed_rounds(
    dataset: str = "mnist",
    alpha: float = 0.5,
    num_clients: int = 8,
    num_rounds: int = 20,
    top_k_ratio: float = 0.20,
    seed: int = 42,
):
    """
    Runs AQ-PQFL FL training once so every K value is benchmarked on identical
    compressed payloads (exact apples-to-apples crypto & radio comparison).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load_federated_dataset(
        dataset=dataset, num_clients=num_clients, alpha=alpha, seed=seed
    )
    print_distribution_summary(
        dataset_name=data["name"],
        alpha=alpha,
        counts=data["counts"],
        stats=data["stats"],
        test_samples=data["test_samples"],
    )

    client_loaders = data["client_loaders"]
    test_loader = data["test_loader"]
    client_weights = np.array([len(loader.dataset) for loader in client_loaders], dtype=np.float64)
    client_weights /= client_weights.sum()
    global_model = data["model_fn"]()

    round_payloads: list[list[bytes]] = []
    acc_history = []

    print(f"\nTraining AQ-PQFL base trajectory ({num_rounds} rounds, {num_clients} clients)...")
    for rnd in range(1, num_rounds + 1):
        payloads_r = []
        round_deltas = []
        for cid in range(num_clients):
            delta = train_local_client(
                global_model,
                client_loaders[cid],
                epochs=data["local_epochs"],
                lr=data["lr"],
            )
            blob = compress_gradients(delta, top_k_ratio=top_k_ratio, quantize_int8=True)
            payloads_r.append(blob)
            round_deltas.append(decompress_gradients(blob))

        new_state = global_model.state_dict()
        for k in new_state:
            avg_delta = sum(
                float(client_weights[cid]) * round_deltas[cid][k]
                for cid in range(num_clients)
            )
            new_state[k] = new_state[k] + avg_delta
        global_model.load_state_dict(new_state)

        acc = evaluate_global(global_model, test_loader)
        round_payloads.append(payloads_r)
        acc_history.append(round(acc, 2))

    return round_payloads, acc_history


def evaluate_rotation_interval(
    k_val: int | str,
    round_payloads: list[list[bytes]],
    final_acc: float,
    num_rounds: int,
    num_clients: int,
) -> dict:
    interval = None if k_val == "static" else int(k_val)
    agents = [PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=interval) for _ in range(num_clients)]

    handshakes = 0
    handshake_bytes = 0
    framing_bytes = 0
    raw_compressed_bytes = 0
    total_wire_bytes = 0
    total_fragments = 0
    total_energy_mj = 0.0
    total_crypto_ms = 0.0

    for rnd_idx, payloads_r in enumerate(round_payloads):
        for cid, blob in enumerate(payloads_r):
            res = agents[cid].encrypt_payload(blob)
            # Confirm round-trip decryption integrity
            recovered = agents[cid].decrypt_payload(res["packet_bytes"])
            assert recovered == blob, f"Decryption mismatch at round {rnd_idx+1}, client {cid}"

            radio = profile_iot_radio(res["total_wire_bytes"], mtu_bytes=127)
            if res["did_rekey"]:
                handshakes += 1
            handshake_bytes += res["handshake_bytes"]
            framing_bytes += res["framing_bytes"]
            raw_compressed_bytes += len(blob)
            total_wire_bytes += res["total_wire_bytes"]
            total_fragments += radio["mtu_fragments"]
            total_energy_mj += radio["radio_energy_mj"]
            total_crypto_ms += res["crypto_ms"]

    crypto_bytes = handshake_bytes + framing_bytes
    crypto_overhead_pct = (crypto_bytes / total_wire_bytes) * 100.0
    handshake_share_pct = (handshake_bytes / total_wire_bytes) * 100.0
    exposure_rounds = num_rounds if k_val == "static" else min(int(k_val), num_rounds)
    exposure_label = f"∞ ({num_rounds}+)" if k_val == "static" else str(exposure_rounds)

    return {
        "k_label": str(k_val),
        "exposure_rounds": exposure_rounds,
        "exposure_label": exposure_label,
        "handshakes": handshakes,
        "handshake_kb": round(handshake_bytes / 1024.0, 2),
        "payload_kb": round(raw_compressed_bytes / 1024.0, 2),
        "total_wire_kb": round(total_wire_bytes / 1024.0, 2),
        "mtu_fragments": total_fragments,
        "energy_mj": round(total_energy_mj, 2),
        "crypto_overhead_pct": round(crypto_overhead_pct, 2),
        "handshake_share_pct": round(handshake_share_pct, 2),
        "crypto_ms": round(total_crypto_ms, 2),
        "final_accuracy": final_acc,
    }


def find_elbow_index(rows: list[dict]) -> int:
    """
    Identifies the knee/elbow on the finite-rotation Pareto curve between
    log(exposure_window) and crypto_overhead_pct using maximum perpendicular
    distance to the chord connecting K=1 and the largest finite K.
    """
    finite_idxs = [i for i, r in enumerate(rows) if r["k_label"] != "static"]
    if len(finite_idxs) <= 2:
        return finite_idxs[0]

    xs = np.log2(np.array([rows[i]["exposure_rounds"] for i in finite_idxs], dtype=np.float64))
    ys = np.array([rows[i]["crypto_overhead_pct"] for i in finite_idxs], dtype=np.float64)

    x_norm = (xs - xs.min()) / max(1e-9, xs.max() - xs.min())
    y_norm = (ys - ys.min()) / max(1e-9, ys.max() - ys.min())

    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    dists = []
    for x, y in zip(x_norm, y_norm):
        pt = np.array([x, y])
        d = abs(line_vec[0] * (p1[1] - pt[1]) - line_vec[1] * (p1[0] - pt[0])) / max(1e-9, line_len)
        dists.append(d)

    best_local = int(np.argmax(dists))
    return finite_idxs[best_local]


def plot_rotation_sweep(rows: list[dict], elbow_idx: int, dataset: str, alpha: float, num_clients: int, num_rounds: int):
    labels = [r["k_label"] for r in rows]
    x = np.arange(len(labels))
    elbow = rows[elbow_idx]

    handshake_kb = np.array([r["handshake_kb"] for r in rows])
    total_kb = np.array([r["total_wire_kb"] for r in rows])
    energy_mj = np.array([r["energy_mj"] for r in rows])
    fragments = np.array([r["mtu_fragments"] for r in rows])
    crypto_pct = np.array([r["crypto_overhead_pct"] for r in rows])
    exposure = np.array([r["exposure_rounds"] for r in rows], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))

    # Panel 1: ML-KEM-768 Handshake Overhead (KB) & Handshake Share
    bar_colors = ["#0d9488" if i == elbow_idx else "#64748b" for i in range(len(rows))]
    bar_colors[-1] = "#94a3b8"  # static muted gray
    bars = axes[0].bar(x, handshake_kb, color=bar_colors, edgecolor="black", linewidth=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_xlabel("Key-Rotation Interval K (rounds)")
    axes[0].set_ylabel("ML-KEM-768 Handshake Data (KB)")
    axes[0].set_title("Handshake Overhead vs. Rotation K")
    axes[0].grid(True, axis="y", alpha=0.3)
    for idx, bar in enumerate(bars):
        tag = "★" if idx == elbow_idx else ""
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(handshake_kb) * 0.02,
            f"{handshake_kb[idx]:.1f}{tag}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold" if idx == elbow_idx else "normal",
        )

    # Panel 2: Security–Efficiency Pareto Tradeoff Curve (Exposure Window vs Crypto Overhead %)
    finite_mask = np.array([r["k_label"] != "static" for r in rows])
    axes[1].plot(
        exposure[finite_mask],
        crypto_pct[finite_mask],
        color="#0f766e",
        marker="o",
        linewidth=2,
        markersize=7,
        label="Periodic rotation",
    )
    axes[1].scatter(
        [exposure[~finite_mask][0]],
        [crypto_pct[~finite_mask][0]],
        color="#dc2626",
        marker="X",
        s=110,
        zorder=5,
        label="Static key (unbounded exposure)",
    )
    axes[1].scatter(
        [elbow["exposure_rounds"]],
        [elbow["crypto_overhead_pct"]],
        color="#f59e0b",
        edgecolor="black",
        marker="*",
        s=260,
        zorder=6,
        label=f"Elbow / Optimal K={elbow['k_label']}",
    )
    for r in rows:
        if r["k_label"] == "1":
            offset = (8, 0)
            ha = "left"
        elif r["k_label"] == "2":
            offset = (8, 2)
            ha = "left"
        elif r["k_label"] == elbow["k_label"]:
            offset = (8, 10)
            ha = "left"
        elif r["k_label"] == "10":
            offset = (0, 8)
            ha = "center"
        elif r["k_label"] == "20":
            offset = (0, 10)
            ha = "center"
        else:  # static
            offset = (-4, -14)
            ha = "right"
        axes[1].annotate(
            f"K={r['k_label']}",
            (r["exposure_rounds"], r["crypto_overhead_pct"]),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=8,
            fontweight="bold" if r["k_label"] == elbow["k_label"] else "normal",
        )
    axes[1].set_xlim(0.2, exposure.max() + 2.2)
    axes[1].set_ylim(-0.35, crypto_pct.max() + 0.9)
    axes[1].set_xlabel("Key Exposure Window (rounds)")
    axes[1].set_ylabel("Crypto Overhead (% of wire bytes)")
    axes[1].set_title("Security–Overhead Tradeoff (Elbow K*)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8)

    # Panel 3: Total Radio Energy (mJ) with MTU Fragments annotations
    line_color = "#1d4ed8"
    axes[2].plot(x, energy_mj, marker="s", color=line_color, linewidth=2, markersize=7, label="Total Radio Energy (mJ)")
    axes[2].scatter(
        [elbow_idx],
        [energy_mj[elbow_idx]],
        color="#f59e0b",
        edgecolor="black",
        marker="*",
        s=260,
        zorder=6,
        label=f"Optimal K={elbow['k_label']}",
    )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_xlabel("Key-Rotation Interval K (rounds)")
    axes[2].set_ylabel("Total Radio Energy (mJ)")
    axes[2].set_title("Total Energy & 127B Fragments vs. K")
    axes[2].grid(True, alpha=0.3)
    y_span = max(1.0, energy_mj.max() - energy_mj.min())
    axes[2].set_xlim(-0.5, len(rows) - 0.5)
    axes[2].set_ylim(energy_mj.min() - y_span * 0.24, energy_mj.max() + y_span * 0.24)
    for i in range(len(rows)):
        label_txt = f"{fragments[i]:,} frags"
        if i == elbow_idx:
            dx, dy, ha = 0, 14, "center"
        elif i == 0:
            dx, dy, ha = -6, 10, "left"
        elif i == len(rows) - 2:  # K=20
            dx, dy, ha = -4, 14, "center"
        elif i == len(rows) - 1:  # static
            dx, dy, ha = 0, -14, "center"
        else:
            dx, dy, ha = 0, 10, "center"
        axes[2].annotate(
            label_txt,
            (x[i], energy_mj[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=7,
        )
    axes[2].legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"AQ-PQFL Key-Rotation Interval Sweep — {dataset.upper()} (α={alpha}, {num_clients} clients, "
        f"{num_rounds} rounds) | Final Acc={rows[0]['final_accuracy']:.2f}%",
        fontsize=12,
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig("rotation_sweep.png", dpi=200, bbox_inches="tight")


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL ML-KEM-768 Key-Rotation Sweep")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "synthetic"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--top-k", type=float, default=0.20)
    return parser.parse_args()


def main():
    args = parse_args()
    round_payloads, acc_history = collect_compressed_rounds(
        dataset=args.dataset,
        alpha=args.alpha,
        num_clients=args.clients,
        num_rounds=args.rounds,
        top_k_ratio=args.top_k,
    )
    final_acc = acc_history[-1]

    rows = [
        evaluate_rotation_interval(k_val, round_payloads, final_acc, args.rounds, args.clients)
        for k_val in ROTATION_INTERVALS
    ]
    elbow_idx = find_elbow_index(rows)
    elbow = rows[elbow_idx]

    with open("rotation_sweep.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "K",
            "Exposure Window (rounds)",
            "Handshakes",
            "Handshake Data (KB)",
            "Total Wire Data (KB)",
            "MTU Fragments (127B)",
            "Radio Energy (mJ)",
            "Crypto Overhead (%)",
            "Handshake Share (%)",
            "Total Crypto Time (ms)",
            "Final Accuracy (%)",
            "Recommended Elbow",
        ])
        for i, r in enumerate(rows):
            writer.writerow([
                r["k_label"],
                r["exposure_label"],
                r["handshakes"],
                r["handshake_kb"],
                r["total_wire_kb"],
                r["mtu_fragments"],
                r["energy_mj"],
                r["crypto_overhead_pct"],
                r["handshake_share_pct"],
                r["crypto_ms"],
                r["final_accuracy"],
                "yes" if i == elbow_idx else "no",
            ])

    print("\n" + "=" * 116)
    print(
        f"{'K':<8} | {'Exposure':<10} | {'HS':>4} | {'HS (KB)':>8} | {'Total (KB)':>10} | "
        f"{'Fragments':>9} | {'Energy (mJ)':>11} | {'Crypto %':>8} | {'HS %':>6} | {'Crypto ms':>9}"
    )
    print("-" * 116)
    for i, r in enumerate(rows):
        marker = "  <-- elbow" if i == elbow_idx else ""
        print(
            f"{r['k_label']:<8} | {r['exposure_label']:<10} | {r['handshakes']:>4d} | "
            f"{r['handshake_kb']:>8.2f} | {r['total_wire_kb']:>10.2f} | {r['mtu_fragments']:>9d} | "
            f"{r['energy_mj']:>11.2f} | {r['crypto_overhead_pct']:>7.2f}% | "
            f"{r['handshake_share_pct']:>5.2f}% | {r['crypto_ms']:>9.2f}{marker}"
        )
    print("=" * 116)
    print(
        f"Optimal elbow K={elbow['k_label']} (exposure={elbow['exposure_label']} rounds, "
        f"crypto overhead={elbow['crypto_overhead_pct']:.2f}%, final accuracy={final_acc:.2f}%)"
    )

    plot_rotation_sweep(rows, elbow_idx, args.dataset, args.alpha, args.clients, args.rounds)
    print("Saved rotation_sweep.csv and rotation_sweep.png")


if __name__ == "__main__":
    main()
