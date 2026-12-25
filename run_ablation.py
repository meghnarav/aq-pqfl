"""
Issue #2: Compression Ablation & Symmetric AEAD Cipher Benchmark for AQ-PQFL.

All four compression variants use identical cryptographic framing:
  - zlib-compressed payloads (apples-to-apples; Float32 baseline is NOT uncompressed)
  - cached ML-KEM-768 (K=5) + HKDF-SHA256 + AES-256-GCM with header AAD
  - ML-DSA-65 signatures over `header || nonce || ciphertext`
  - exact downlink global model broadcast accounting via shared `ByteLedger`

Part B benchmarks AES-256-GCM vs. ChaCha20-Poly1305 on Apple Silicon / host CPU.
Note: host CPU throughput reflects hardware AES acceleration where present,
not constrained microcontrollers lacking AES instructions.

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

from accounting import ACCOUNTING_CSV_COLUMNS, ByteLedger
from compression import compress_gradients, decompress_gradients, profile_iot_radio
from model_and_data import load_federated_dataset, print_distribution_summary
from pqc_crypto import MLDSASigner, PQCSessionManager
from run_benchmark import compute_model_digest, evaluate_global, train_local_client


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
    expected_shapes = {k: tuple(v.shape) for k, v in global_model.state_dict().items()}

    agents = [
        PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=5, client_id=f"client-{i}")
        for i in range(num_clients)
    ]
    signers = [MLDSASigner("ML-DSA-65") for _ in range(num_clients)]
    registry = {f"client-{i}": signers[i].public_key for i in range(num_clients)}

    ledger = ByteLedger()
    total_fragments = 0
    total_energy_mj = 0.0
    total_crypto_ms = 0.0
    acc_history = []
    collected_payloads: list[bytes] = []

    for rnd in range(1, num_rounds + 1):
        round_deltas = []
        model_digest = compute_model_digest(global_model)
        dl_blob_len = len(compress_gradients(global_model.state_dict(), top_k_ratio=1.0, quantize_int8=False))

        for cid in range(num_clients):
            delta = train_local_client(
                global_model,
                client_loaders[cid],
                epochs=data["local_epochs"],
                lr=data["lr"],
            )

            if variant_key == "float32_zlib":
                payload = compress_gradients(delta, top_k_ratio=1.0, quantize_int8=False)
            elif variant_key == "topk_only":
                payload = compress_gradients(delta, top_k_ratio=top_k_ratio, quantize_int8=False)
            elif variant_key == "int8_only":
                payload = compress_gradients(delta, top_k_ratio=1.0, quantize_int8=True)
            elif variant_key == "topk_int8":
                payload = compress_gradients(delta, top_k_ratio=top_k_ratio, quantize_int8=True)
            else:
                raise ValueError(f"Unknown variant: {variant_key}")

            crypto_res = agents[cid].encrypt_payload(
                payload, client_id=f"client-{cid}", round_num=rnd, model_hash=model_digest
            )
            sig, sign_ms = signers[cid].sign_packet(
                crypto_res["header_bytes"], crypto_res["nonce"], crypto_res["ciphertext"]
            )
            valid, verify_ms = MLDSASigner.verify_packet(
                crypto_res["header_bytes"],
                crypto_res["nonce"],
                crypto_res["ciphertext"],
                sig,
                registry[f"client-{cid}"],
            )
            assert valid, "Signature verification failed"
            decrypted_blob = agents[cid].decrypt_payload(
                crypto_res["packet_bytes"],
                expected_client_id=f"client-{cid}",
                expected_round=rnd,
                expected_model_hash=model_digest,
            )
            recovered_delta = decompress_gradients(decrypted_blob, expected_shapes=expected_shapes)
            if variant_key == "topk_int8":
                collected_payloads.append(payload)

            entry = ledger.add(
                uplink_payload_bytes=len(payload),
                downlink_model_bytes=dl_blob_len,
                kem_handshake_bytes=crypto_res["handshake_bytes"],
                dsa_signature_bytes=len(sig),
                aead_framing_bytes=crypto_res["framing_bytes"],
            )
            radio = profile_iot_radio(entry["total_wire_bytes"], mtu_bytes=127)
            total_fragments += radio["mtu_fragments"]
            total_energy_mj += radio["radio_energy_mj"]
            total_crypto_ms += crypto_res["crypto_ms"] + sign_ms + verify_ms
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
        "ledger": ledger,
        "avg_uplink_kb": round((ledger.uplink_payload_bytes / num_updates) / 1024.0, 2),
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
        total_overhead_bytes = sum(12 + (len(ct) - len(p)) for ct, p in zip(ciphertexts, payloads))

        t0 = time.perf_counter()
        for _ in range(repeats):
            for n, ct in zip(nonces, ciphertexts):
                _ = aead.decrypt(n, ct, aad)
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
    uplink_kb = [r["ledger"].as_kb_dict()["uplink_kb"] for r in ablation_rows]
    avg_up_kb = [r["avg_uplink_kb"] for r in ablation_rows]
    accs = [r["final_accuracy"] for r in ablation_rows]
    cuts = [r["uplink_cut_pct"] for r in ablation_rows]
    colors = ["#64748b", "#0ea5e9", "#f59e0b", "#0d9488"]

    # Panel 1: Uplink payload KB (apples-to-apples, all zlib-compressed)
    bars1 = axes[0].bar(labels, uplink_kb, color=colors, edgecolor="#0f172a", linewidth=0.5)
    axes[0].set_title("Uplink Payload (KB, all zlib-compressed)")
    axes[0].set_ylabel("Total Uplink Payload (KB)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].set_ylim(0, max(uplink_kb) * 1.28)
    axes[0].tick_params(axis="x", labelsize=8.5)
    for bar, kb, avg_kb, acc, cut in zip(bars1, uplink_kb, avg_up_kb, accs, cuts):
        tag = f"{avg_kb:.1f} KB/upd\n({acc:.2f}%)" if cut == 0 else f"{avg_kb:.1f} KB/upd\n-{cut:.1f}% | {acc:.2f}%"
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(uplink_kb) * 0.02,
            tag,
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold" if cut == max(cuts) else "normal",
        )

    # Panel 2: Exact bidirectional byte breakdown (showing downlink dominates!)
    x2 = np.arange(len(ablation_rows))
    comp_specs = [
        ("downlink_kb", "Downlink Model", "#94a3b8"),
        ("uplink_kb", "Uplink Payload", "#0d9488"),
        ("dsa_kb", "ML-DSA-65 Sig", "#f59e0b"),
        ("kem_kb", "ML-KEM-768 HS", "#dc2626"),
        ("aead_kb", "AEAD+Header", "#1d4ed8"),
    ]
    bottom = np.zeros(len(ablation_rows))
    for field, lbl, col in comp_specs:
        vals = np.array([r["ledger"].as_kb_dict()[field] for r in ablation_rows])
        axes[1].bar(x2, vals, bottom=bottom, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        bottom += vals
    for i, total in enumerate(bottom):
        axes[1].text(i, total + bottom.max() * 0.02, f"{total:,.0f} KB", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylabel("Total Bidirectional Wire Data (KB)")
    axes[1].set_title("Total Wire Budget (incl. Downlink & ML-DSA-65)")
    axes[1].set_ylim(0, bottom.max() * 1.24)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=7)

    # Panel 3: AEAD Cipher Throughput (host CPU / Apple Silicon caveat noted in title)
    c_names = [r["cipher"] for r in cipher_rows]
    x3 = np.arange(len(c_names))
    w = 0.34
    enc_tp = [r["enc_mb_s"] for r in cipher_rows]
    dec_tp = [r["dec_mb_s"] for r in cipher_rows]
    b_enc = axes[2].bar(x3 - w / 2, enc_tp, width=w, color="#0d9488", label="Encrypt (MB/s)", edgecolor="#0f172a", linewidth=0.5)
    b_dec = axes[2].bar(x3 + w / 2, dec_tp, width=w, color="#1d4ed8", label="Decrypt (MB/s)", edgecolor="#0f172a", linewidth=0.5)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(c_names, fontsize=9)
    axes[2].set_ylabel("Throughput (MB/s)")
    axes[2].set_title("AEAD Throughput (Host CPU w/ HW AES)")
    max_tp = max(enc_tp + dec_tp)
    axes[2].set_ylim(0, max_tp * 1.28)
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=8)
    for bar, val, r in zip(b_enc, enc_tp, cipher_rows):
        axes[2].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + max_tp * 0.025, f"{val:,.0f} MB/s\n({r['avg_enc_ms']:.3f} ms)", ha="center", va="bottom", fontsize=7.5)
    for bar, val, r in zip(b_dec, dec_tp, cipher_rows):
        axes[2].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + max_tp * 0.025, f"{val:,.0f} MB/s\n({r['avg_dec_ms']:.3f} ms)", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle(
        f"AQ-PQFL Sorted-Delta Ablation (ML-KEM-768 K=5 + ML-DSA-65) & Host-CPU AEAD Benchmark — "
        f"{dataset.upper()} (α={alpha}, {num_clients} clients, {num_rounds} rounds)",
        fontsize=11.5,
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
        ("float32_zlib", "Float32\n+ zlib"),
        ("topk_only", "Top-K\n+ zlib"),
        ("int8_only", "INT8\n+ zlib"),
        ("topk_int8", "Top-K + INT8\n+ zlib"),
    ]
    plain_names = {
        "float32_zlib": "Float32 + zlib (Baseline)",
        "topk_only": "Top-K only (sorted-delta)",
        "int8_only": "INT8 only (dense)",
        "topk_int8": "Top-K + INT8 (AQ-PQFL)",
    }

    ablation_rows = []
    aq_payloads: list[bytes] = []
    for key, label in variants:
        print(f"\nRunning ablation: {plain_names[key]} (ML-KEM-768 K=5 + ML-DSA-65)...")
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

    base_uplink_kb = ablation_rows[0]["ledger"].as_kb_dict()["uplink_kb"]
    base_total_kb = ablation_rows[0]["ledger"].as_kb_dict()["total_kb"]
    for row in ablation_rows:
        kb = row["ledger"].as_kb_dict()
        row["uplink_cut_pct"] = round((1.0 - kb["uplink_kb"] / base_uplink_kb) * 100.0, 2)
        row["total_cut_pct"] = round((1.0 - kb["total_kb"] / base_total_kb) * 100.0, 2)

    with open("ablation_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["Variant", "Final Accuracy (%)", "Avg Uplink (KB)", "Uplink Cut vs Float32+zlib (%)", "Total Cut (%)"]
            + ACCOUNTING_CSV_COLUMNS
            + ["Total 127B MTU Fragments", "Total Radio Energy (mJ)", "Total Crypto Time (ms)"]
        )
        for r in ablation_rows:
            writer.writerow(
                [r["plain_name"], r["final_accuracy"], r["avg_uplink_kb"], r["uplink_cut_pct"], r["total_cut_pct"]]
                + r["ledger"].as_kb_row()
                + [r["mtu_fragments"], r["energy_mj"], r["crypto_ms"]]
            )

    print("\n" + "=" * 134)
    print(
        f"{'Variant':<26} | {'Acc %':>6} | {'Avg Up':>7} | {'Up Cut':>7} | {'Up KB':>8} | "
        f"{'Down KB':>9} | {'KEM KB':>6} | {'DSA KB':>6} | {'AEAD KB':>7} | {'Total KB':>9} | {'Energy mJ':>9}"
    )
    print("-" * 134)
    for r in ablation_rows:
        l = r["ledger"].as_kb_dict()
        print(
            f"{r['plain_name']:<26} | {r['final_accuracy']:>6.2f} | {r['avg_uplink_kb']:>7.2f} | "
            f"{r['uplink_cut_pct']:>6.2f}% | {l['uplink_kb']:>8.2f} | {l['downlink_kb']:>9.2f} | "
            f"{l['kem_kb']:>6.2f} | {l['dsa_kb']:>6.2f} | {l['aead_kb']:>7.2f} | {l['total_kb']:>9.2f} | {r['energy_mj']:>9.2f}"
        )
    print("=" * 134)

    print(f"\nBenchmarking AEAD ciphers on {len(aq_payloads)} sorted-delta payloads x {args.cipher_repeats} repeats (host CPU)...")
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
            "Platform Note",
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
                "Apple Silicon / host CPU (HW AES acceleration; not MCU)",
            ])

    print("\n" + "=" * 96)
    print(f"{'Cipher':<20} | {'OH/msg (B)':>10} | {'Enc (ms)':>9} | {'Dec (ms)':>9} | {'Enc (MB/s)':>10} | {'Dec (MB/s)':>10}")
    print("-" * 96)
    for r in cipher_rows:
        print(
            f"{r['cipher']:<20} | {r['overhead_per_msg_bytes']:>10d} | {r['avg_enc_ms']:>9.4f} | "
            f"{r['avg_dec_ms']:>9.4f} | {r['enc_mb_s']:>10.1f} | {r['dec_mb_s']:>10.1f}"
        )
    print("=" * 96)

    plot_ablation_and_ciphers(
        ablation_rows, cipher_rows, args.dataset, args.alpha, args.clients, args.rounds
    )
    print("Saved ablation_summary.csv, cipher_comparison.csv, and ablation_results.png")


if __name__ == "__main__":
    main()
