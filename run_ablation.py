"""
Compression ablation, and an AEAD cipher micro-benchmark.

All variants use the same protocol, keys, signatures, zlib, and Float32 downlink; only the
uplink encoding changes. The cipher benchmark runs on the host CPU, which has AES
instructions, so it says nothing about microcontrollers without them.

Outputs: ablation_summary.csv, cipher_comparison.csv, ablation_results.png
"""

import argparse
import csv
import os
import time

import matplotlib.pyplot as plt
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

from accounting import ACCOUNTING_CSV_COLUMNS
from fl_simulation import FederationConfig, mean_ledger, mean_sd, output_path, parse_seeds, run_many
from model_and_data import DATASETS, default_clients, load_federated_dataset
from plotting import save, stacked_bytes


def benchmark_ciphers(payloads: list[bytes], repeats: int = 20) -> list[dict]:
    """Benchmarks AES-256-GCM vs ChaCha20-Poly1305 on update-sized payloads."""
    key = os.urandom(32)
    ciphers = [
        ("AES-256-GCM", AESGCM(key)),
        ("ChaCha20-Poly1305", ChaCha20Poly1305(key)),
    ]
    nonces = [os.urandom(12) for _ in range(len(payloads))]
    aad = b"AQP1-benchmark-aad"
    total_plain_mb = (sum(len(p) for p in payloads) * repeats) / (1024.0 * 1024.0)
    num_ops = len(payloads) * repeats

    results = []
    for name, aead in ciphers:
        for p, n in zip(payloads[:5], nonces[:5]):
            ct = aead.encrypt(n, p, aad)
            _ = aead.decrypt(n, ct, aad)

        t0 = time.perf_counter()
        ciphertexts = []
        for _ in range(repeats):
            ciphertexts = [aead.encrypt(n, p, aad) for p, n in zip(payloads, nonces)]
        enc_sec = time.perf_counter() - t0

        tag_overhead_per_msg = len(ciphertexts[0]) - len(payloads[0])
        msg_overhead_bytes = 12 + tag_overhead_per_msg

        t0 = time.perf_counter()
        for _ in range(repeats):
            for n, ct in zip(nonces, ciphertexts):
                _ = aead.decrypt(n, ct, aad)
        dec_sec = time.perf_counter() - t0

        results.append({
            "cipher": name,
            "overhead_per_msg_bytes": msg_overhead_bytes,
            "avg_enc_ms": round((enc_sec / num_ops) * 1000.0, 4),
            "avg_dec_ms": round((dec_sec / num_ops) * 1000.0, 4),
            "enc_mb_s": round(total_plain_mb / max(1e-9, enc_sec), 1),
            "dec_mb_s": round(total_plain_mb / max(1e-9, dec_sec), 1),
        })

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL compression ablation and cipher benchmark")
    parser.add_argument("--dataset", default="mnist", choices=DATASETS)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--clients", type=int, default=None, help="Honest clients (default: 8, or 9 for nbaiot)")
    parser.add_argument("--seeds", default="42,123,2026")
    parser.add_argument("--top-k", type=float, default=0.20)
    parser.add_argument("--train-samples", type=int, default=None, help="MNIST subset size (default: all 60,000)")
    parser.add_argument("--cipher-repeats", type=int, default=20)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    args.clients = args.clients or default_clients(args.dataset)
    return args


def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    load_federated_dataset(args.dataset, args.clients, args.alpha, seeds[0], args.train_samples)
    variants = [
        ("Float32 + zlib (baseline)", "Float32", 1.0, False),
        ("Top-K only", "Top-K", args.top_k, False),
        ("INT8 only", "INT8", 1.0, True),
        ("Top-K + INT8 (AQ-PQFL)", "Top-K + INT8", args.top_k, True),
    ]
    configs = [
        FederationConfig(
            dataset=args.dataset, alpha=args.alpha, num_clients=args.clients, num_rounds=args.rounds,
            seed=seed, train_samples=args.train_samples, top_k_ratio=top_k, quantize_int8=int8,
        )
        for _, _, top_k, int8 in variants
        for seed in seeds
    ]
    print(f"Running {len(configs)} experiments...")
    results = run_many(configs, args.workers)

    rows = []
    for i, (label, short, _, _) in enumerate(variants):
        runs = results[i * len(seeds): (i + 1) * len(seeds)]
        ledger = mean_ledger(runs)
        base = rows[0]["ledger"] if rows else ledger
        rows.append({
            "label": label, "short": short, "ledger": ledger,
            "acc": mean_sd([r["accuracy"][-1] for r in runs]),
            "per_update_kb": ledger.uplink_payload_bytes / (args.clients * args.rounds) / 1024,
            "uplink_cut": 100 * (1 - ledger.uplink_payload_bytes / base.uplink_payload_bytes),
            "total_cut": 100 * (1 - ledger.total_wire_bytes / base.total_wire_bytes),
            "frames": round(np.mean([r["frames"] for r in runs])),
        })

    with open(output_path(args.dataset, "ablation_summary.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["Variant", "Seeds", "Accuracy Mean (%)", "Accuracy SD (%)", "Avg Update (KB)", "Uplink Cut (%)", "Total Cut (%)"]
            + ACCOUNTING_CSV_COLUMNS + ["127B Frames (min)"]
        )
        for r in rows:
            writer.writerow(
                [r["label"], len(seeds)]
                + [round(v, 2) for v in (*r["acc"], r["per_update_kb"], r["uplink_cut"], r["total_cut"])]
                + r["ledger"].as_kb_row() + [r["frames"]]
            )
    for r in rows:
        print(
            f"{r['label']:<27} | acc {r['acc'][0]:.2f}±{r['acc'][1]:.2f} | {r['per_update_kb']:>7.2f} KB/update | "
            f"uplink -{r['uplink_cut']:.1f}% | total -{r['total_cut']:.1f}%"
        )

    # The cipher only sees opaque bytes, so random data of the measured size is equivalent.
    size = round(rows[-1]["per_update_kb"] * 1024)
    cipher_rows = benchmark_ciphers([os.urandom(size) for _ in range(120)], repeats=args.cipher_repeats)
    with open(output_path(args.dataset, "cipher_comparison.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Cipher", "Message Size (B)", "Overhead per Msg (B)", "Avg Encrypt (ms)", "Avg Decrypt (ms)",
            "Encrypt (MB/s)", "Decrypt (MB/s)", "Platform Note",
        ])
        for r in cipher_rows:
            writer.writerow([
                r["cipher"], size, r["overhead_per_msg_bytes"], r["avg_enc_ms"], r["avg_dec_ms"],
                r["enc_mb_s"], r["dec_mb_s"], "Host CPU with AES instructions; not a microcontroller",
            ])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5))
    names = [r["short"] for r in rows]
    bars = axes[0].bar(names, [r["per_update_kb"] for r in rows], color=["#64748b", "#0ea5e9", "#f59e0b", "#0d9488"])
    axes[0].bar_label(bars, [f"{r['per_update_kb']:.1f} KB\n{r['acc'][0]:.2f}%" for r in rows], fontsize=8)
    axes[0].set_title("Update size (KB) and final accuracy")
    axes[0].set_ylabel("KB per update")
    axes[0].margins(y=0.2)
    stacked_bytes(axes[1], names, [r["ledger"] for r in rows], "Traffic with Float32 downlink")
    x = np.arange(len(cipher_rows))
    for offset, key, label, color in ((-0.18, "enc_mb_s", "Encrypt", "#0d9488"), (0.18, "dec_mb_s", "Decrypt", "#1d4ed8")):
        axes[2].bar(x + offset, [r[key] for r in cipher_rows], width=0.34, color=color, label=label)
    axes[2].set_xticks(x, [r["cipher"] for r in cipher_rows])
    axes[2].set_ylabel("MB/s")
    axes[2].set_title("AEAD throughput (host CPU with AES instructions)")
    axes[2].legend(fontsize=8)
    fig.suptitle(
        f"{args.dataset.upper()}, α={args.alpha}, {args.clients} clients, {args.rounds} rounds, mean of {len(seeds)} seeds"
    )
    save(fig, output_path(args.dataset, "ablation_results.png"))
    print("Saved " + ", ".join(output_path(args.dataset, n) for n in ("ablation_summary.csv", "cipher_comparison.csv", "ablation_results.png")))


if __name__ == "__main__":
    main()
