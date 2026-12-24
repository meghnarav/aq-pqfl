"""
Issue #2: Compression Ablation & Symmetric AEAD Cipher Benchmark for AQ-PQFL.

Part A — Compression Ablation (all using cached ML-KEM-768 K=5 + AES-256-GCM):
  1. Float32 (uncompressed baseline)
  2. Top-K only (top_k_ratio=0.20, float32 values)
  3. INT8 only (all weights, symmetric int8 quantization)
  4. Top-K + INT8 (full AQ-PQFL compression)

Part B — Symmetric Cipher Comparison on real compressed AQ-PQFL payloads:
  - AES-256-GCM vs. ChaCha20-Poly1305 (via `cryptography`)
  - Reports encrypt/decrypt latency (ms), framing overhead (bytes/KB), throughput (MB/s)

Outputs: ablation_summary.csv, cipher_comparison.csv, ablation_results.png
"""

import argparse
import csv
import os
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

from model_and_data import load_federated_dataset, print_distribution_summary
from pqc_crypto import PQCSessionManager
from compression import (
    compress_gradients,
    decompress_gradients,
    profile_iot_radio,
    serialize_raw_gradients,
)
from run_benchmark import evaluate_global, train_local_client


def run_ablation_variant(
    variant_key: str,
    dataset: str = "mnist",
    alpha: float = 0.5,
    num_clients: int = 8,
    num_rounds: int = 15,
    top_k_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[dict, list[bytes]]:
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

    agents = [PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=5) for _ in range(num_clients)]

    total_wire_bytes = 0
    total_fragments = 0
    total_energy_mj = 0.0
    total_crypto_ms = 0.0
    acc_history = []
    collected_payloads: list[bytes] = []

    for _rnd in range(1, num_rounds + 1):
        round_deltas = []
        for cid in range(num_clients):
            delta = train_local_client(
                global_model,
                client_loaders[cid],
                epochs=data["local_epochs"],
                lr=data["lr"],
            )

            if variant_key == "float32":
                payload = serialize_raw_gradients(delta)
                recovered_delta = delta
            elif variant_key == "topk_only":
                payload = compress_gradients(delta, top_k_ratio=top_k_ratio, quantize_int8=False)
                recovered_delta = None
            elif variant_key == "int8_only":
                payload = compress_gradients(delta, top_k_ratio=1.0, quantize_int8=True)
                recovered_delta = None
            elif variant_key == "topk_int8":
                payload = compress_gradients(delta, top_k_ratio=top_k_ratio, quantize_int8=True)
                recovered_delta = None
            else:
                raise ValueError(f"Unknown variant: {variant_key}")

            crypto_res = agents[cid].encrypt_payload(payload)
            decrypted_blob = agents[cid].decrypt_payload(crypto_res["packet_bytes"])
            if recovered_delta is None:
                recovered_delta = decompress_gradients(decrypted_blob)
            if variant_key == "topk_int8":
                collected_payloads.append(payload)

            radio = profile_iot_radio(crypto_res["total_wire_bytes"], mtu_bytes=127)
            total_wire_bytes += crypto_res["total_wire_bytes"]
            total_fragments += radio["mtu_fragments"]
            total_energy_mj += radio["radio_energy_mj"]
            total_crypto_ms += crypto_res["crypto_ms"]
            round_deltas.append(recovered_delta)

        new_state = global_model.state_dict()
        for k in new_state:
            avg_delta = sum(float(client_weights[cid]) * round_deltas[cid][k] for cid in range(num_clients))
            new_state[k] = new_state[k] + avg_delta
        global_model.load_state_dict(new_state)

        acc_history.append(round(evaluate_global(global_model, test_loader), 2))

    num_updates = num_clients * num_rounds
    row = {
        "key": variant_key,
        "final_accuracy": acc_history[-1],
        "acc_history": acc_history,
        "total_wire_kb": round(total_wire_bytes / 1024.0, 2),
        "avg_update_kb": round((total_wire_bytes / num_updates) / 1024.0, 2),
        "mtu_fragments": total_fragments,
        "energy_mj": round(total_energy_mj, 2),
        "crypto_ms": round(total_crypto_ms, 2),
    }
    return row, collected_payloads


def benchmark_ciphers(payloads: list[bytes], repeats: int = 20) -> list[dict]:
    """Benchmarks AES-256-GCM vs ChaCha20-Poly1305 on real compressed payloads."""
    key = os.urandom(32)
    ciphers = [
        ("AES-256-GCM", AESGCM(key)),
        ("ChaCha20-Poly1305", ChaCha20Poly1305(key)),
    ]
    # Pre-generate nonces so RNG overhead doesn't skew AEAD timing
    sample_payloads = payloads
    nonces = [os.urandom(12) for _ in range(len(sample_payloads))]
    total_plain_bytes_single = sum(len(p) for p in sample_payloads)
    total_plain_bytes_all = total_plain_bytes_single * repeats
    total_plain_mb = total_plain_bytes_all / (1024.0 * 1024.0)
    num_ops = len(sample_payloads) * repeats

    results = []
    for name, aead in ciphers:
        # Warmup
        for p, n in zip(sample_payloads[:5], nonces[:5]):
            ct = aead.encrypt(n, p, None)
            _ = aead.decrypt(n, ct, None)

        # Encrypt timing
        t0 = time.perf_counter()
        ciphertexts = []
        for _ in range(repeats):
            cts = [aead.encrypt(n, p, None) for p, n in zip(sample_payloads, nonces)]
            ciphertexts = cts
        enc_sec = time.perf_counter() - t0

        # Sanity check overhead (12B nonce + 16B tag = 28B per message)
        tag_overhead_per_msg = len(ciphertexts[0]) - len(sample_payloads[0])
        msg_overhead_bytes = 12 + tag_overhead_per_msg
        total_overhead_bytes = sum(12 + (len(ct) - len(p)) for ct, p in zip(ciphertexts, sample_payloads))

        # Decrypt timing
        t0 = time.perf_counter()
        for _ in range(repeats):
            for n, ct in zip(nonces, ciphertexts):
                _ = aead.decrypt(n, ct, None)
        dec_sec = time.perf_counter() - t0

        results.append({
            "cipher": name,
            "key_bits": 256,
            "overhead_per_msg_bytes": msg_overhead_bytes,
            "total_overhead_kb": round(total_overhead_bytes / 1024.0, 2),
            "avg_enc_ms": round((enc_sec / num_ops) * 1000.0, 4),
            "avg_dec_ms": round((dec_sec / num_ops) * 1000.0, 4),
            "enc_mb_s": round(total_plain_mb / max(1e-9, enc_sec), 1),
            "dec_mb_s": round(total_plain_mb / max(1e-9, dec_sec), 1),
            "total_mb": round(total_plain_mb, 2),
        })

    return results


def plot_ablation_and_ciphers(
    ablation_rows: list[dict],
    cipher_rows: list[dict],
    dataset: str,
    alpha: float,
    num_clients: int,
    num_rounds: int,
):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    labels = [r["label"] for r in ablation_rows]
    wire_kb = [r["total_wire_kb"] for r in ablation_rows]
    energy_mj = [r["energy_mj"] for r in ablation_rows]
    accs = [r["final_accuracy"] for r in ablation_rows]
    cuts = [r["reduction_pct"] for r in ablation_rows]
    colors = ["#64748b", "#0ea5e9", "#f59e0b", "#0d9488"]

    # Panel 1: Total Wire Data (KB) + Accuracy & Reduction annotations
    bars1 = axes[0].bar(labels, wire_kb, color=colors, edgecolor="#0f172a", linewidth=0.5)
    axes[0].set_title("Wire Data (KB) — Compression Ablation")
    axes[0].set_ylabel("Total Wire Data (KB)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].set_ylim(0, max(wire_kb) * 1.24)
    axes[0].tick_params(axis="x", labelsize=8.5)
    for bar, kb, acc, cut in zip(bars1, wire_kb, accs, cuts):
        tag = f"{kb:,.0f} KB\n({acc:.2f}%)" if cut == 0 else f"{kb:,.0f} KB\n-{cut:.1f}% | {acc:.2f}%"
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(wire_kb) * 0.02,
            tag,
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold" if cut == max(cuts) else "normal",
        )

    # Panel 2: Total Radio Energy (mJ) + 127B fragments
    frags = [r["mtu_fragments"] for r in ablation_rows]
    bars2 = axes[1].bar(labels, energy_mj, color=colors, edgecolor="#0f172a", linewidth=0.5)
    axes[1].set_title("Radio Energy (mJ) & 127B Fragments")
    axes[1].set_ylabel("Total Radio Energy (mJ)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].set_ylim(0, max(energy_mj) * 1.24)
    axes[1].tick_params(axis="x", labelsize=8.5)
    for bar, e, fr in zip(bars2, energy_mj, frags):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(energy_mj) * 0.02,
            f"{e:,.0f} mJ\n({fr:,} frags)",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    # Panel 3: Symmetric Cipher Throughput (MB/s)
    c_names = [r["cipher"] for r in cipher_rows]
    x = np.arange(len(c_names))
    w = 0.34
    enc_tp = [r["enc_mb_s"] for r in cipher_rows]
    dec_tp = [r["dec_mb_s"] for r in cipher_rows]
    b_enc = axes[2].bar(x - w / 2, enc_tp, width=w, color="#0d9488", label="Encrypt (MB/s)", edgecolor="#0f172a", linewidth=0.5)
    b_dec = axes[2].bar(x + w / 2, dec_tp, width=w, color="#1d4ed8", label="Decrypt (MB/s)", edgecolor="#0f172a", linewidth=0.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(c_names, fontsize=9)
    axes[2].set_ylabel("Throughput (MB/s)")
    axes[2].set_title("AEAD Cipher Throughput (Top-K + INT8 Payloads)")
    max_tp = max(enc_tp + dec_tp)
    axes[2].set_ylim(0, max_tp * 1.25)
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=8)
    for bar, val, r in zip(b_enc, enc_tp, cipher_rows):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_tp * 0.025,
            f"{val:,.0f} MB/s\n({r['avg_enc_ms']:.3f} ms)",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    for bar, val, r in zip(b_dec, dec_tp, cipher_rows):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_tp * 0.025,
            f"{val:,.0f} MB/s\n({r['avg_dec_ms']:.3f} ms)",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    fig.suptitle(
        f"AQ-PQFL Compression Ablation (Cached ML-KEM-768, K=5) & AEAD Cipher Comparison — "
        f"{dataset.upper()} (α={alpha}, {num_clients} clients, {num_rounds} rounds)",
        fontsize=12,
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig("ablation_results.png", dpi=200, bbox_inches="tight")


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL Compression Ablation & Cipher Benchmark")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "synthetic"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--top-k", type=float, default=0.20)
    parser.add_argument("--cipher-repeats", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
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

    variants = [
        ("float32", "Float32\n(Baseline)"),
        ("topk_only", "Top-K\nOnly"),
        ("int8_only", "INT8\nOnly"),
        ("topk_int8", "Top-K +\nINT8"),
    ]
    plain_names = {
        "float32": "Float32 (Baseline)",
        "topk_only": "Top-K only",
        "int8_only": "INT8 only",
        "topk_int8": "Top-K + INT8 (AQ-PQFL)",
    }

    ablation_rows = []
    aq_payloads: list[bytes] = []
    for key, label in variants:
        print(f"\nRunning ablation: {plain_names[key]} (ML-KEM-768, K=5)...")
        row, payloads = run_ablation_variant(
            variant_key=key,
            dataset=args.dataset,
            alpha=args.alpha,
            num_clients=args.clients,
            num_rounds=args.rounds,
            top_k_ratio=args.top_k,
        )
        row["label"] = label
        row["plain_name"] = plain_names[key]
        ablation_rows.append(row)
        if payloads:
            aq_payloads = payloads

    baseline_kb = ablation_rows[0]["total_wire_kb"]
    for row in ablation_rows:
        row["reduction_pct"] = round((1.0 - row["total_wire_kb"] / baseline_kb) * 100.0, 2)

    with open("ablation_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Variant",
            "Final Accuracy (%)",
            "Total Wire Data (KB)",
            "Reduction vs Float32 (%)",
            "Avg Update Size (KB)",
            "Total 127B MTU Fragments",
            "Total Radio Energy (mJ)",
            "Total Crypto Time (ms)",
        ])
        for r in ablation_rows:
            writer.writerow([
                r["plain_name"],
                r["final_accuracy"],
                r["total_wire_kb"],
                r["reduction_pct"],
                r["avg_update_kb"],
                r["mtu_fragments"],
                r["energy_mj"],
                r["crypto_ms"],
            ])

    print("\n" + "=" * 108)
    print(f"{'Variant':<26} | {'Acc (%)':>7} | {'Data (KB)':>10} | {'Cut %':>7} | {'Avg KB':>7} | {'Fragments':>9} | {'Energy (mJ)':>11}")
    print("-" * 108)
    for r in ablation_rows:
        print(
            f"{r['plain_name']:<26} | {r['final_accuracy']:>7.2f} | {r['total_wire_kb']:>10.2f} | "
            f"{r['reduction_pct']:>6.2f}% | {r['avg_update_kb']:>7.2f} | {r['mtu_fragments']:>9d} | {r['energy_mj']:>11.2f}"
        )
    print("=" * 108)

    print(f"\nBenchmarking AEAD ciphers on {len(aq_payloads)} compressed payloads x {args.cipher_repeats} repeats...")
    cipher_rows = benchmark_ciphers(aq_payloads, repeats=args.cipher_repeats)

    with open("cipher_comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Cipher",
            "Key Bits",
            "Overhead per Msg (bytes)",
            "Total Framing Overhead (KB)",
            "Avg Encrypt Time (ms)",
            "Avg Decrypt Time (ms)",
            "Encrypt Throughput (MB/s)",
            "Decrypt Throughput (MB/s)",
        ])
        for r in cipher_rows:
            writer.writerow([
                r["cipher"],
                r["key_bits"],
                r["overhead_per_msg_bytes"],
                r["total_overhead_kb"],
                r["avg_enc_ms"],
                r["avg_dec_ms"],
                r["enc_mb_s"],
                r["dec_mb_s"],
            ])

    print("\n" + "=" * 104)
    print(
        f"{'Cipher':<20} | {'OH/msg (B)':>10} | {'Enc (ms)':>9} | {'Dec (ms)':>9} | "
        f"{'Enc (MB/s)':>10} | {'Dec (MB/s)':>10}"
    )
    print("-" * 104)
    for r in cipher_rows:
        print(
            f"{r['cipher']:<20} | {r['overhead_per_msg_bytes']:>10d} | {r['avg_enc_ms']:>9.4f} | "
            f"{r['avg_dec_ms']:>9.4f} | {r['enc_mb_s']:>10.1f} | {r['dec_mb_s']:>10.1f}"
        )
    print("=" * 104)

    plot_ablation_and_ciphers(
        ablation_rows, cipher_rows, args.dataset, args.alpha, args.clients, args.rounds
    )
    print("Saved ablation_summary.csv, cipher_comparison.csv, and ablation_results.png")


if __name__ == "__main__":
    main()
