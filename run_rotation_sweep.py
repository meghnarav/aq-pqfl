"""
Key-Rotation Interval Sweep Benchmark for Proposed AQ-PQFL
(ML-KEM-768 + HKDF-SHA256 + AES-256-GCM + ML-DSA-65 + Sorted-Delta Top-K + INT8).

Uses shared `ByteLedger` to account explicitly for all five bidirectional wire
components: uplink payload, downlink global model, ML-KEM-768 handshake,
ML-DSA-65 signature, and AEAD header/nonce/tag framing.

Frames `K=5` as a **security policy choice** balancing bounded key-compromise
exposure (5 rounds) against modest handshake overhead relative to per-round
rekeying (`K=1`) — NOT as a mathematically optimal universal constant.

Outputs: rotation_sweep.csv, rotation_sweep.png
"""

import argparse
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from accounting import ACCOUNTING_CSV_COLUMNS, ByteLedger
from compression import compress_gradients, decompress_gradients, profile_iot_radio
from model_and_data import load_federated_dataset, print_distribution_summary
from pqc_crypto import MLDSASigner, PQCSessionManager
from run_benchmark import compute_model_digest, evaluate_global, train_local_client


ROTATION_INTERVALS: list[int | str] = [1, 2, 5, 10, 20, "static"]
POLICY_K = 5


def collect_compressed_rounds(
    dataset: str = "mnist",
    alpha: float = 0.5,
    num_clients: int = 8,
    num_rounds: int = 20,
    top_k_ratio: float = 0.20,
    seed: int = 42,
):
    """Runs AQ-PQFL FL training once so every K value uses identical payloads and downlink sizes."""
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
    expected_shapes = {k: tuple(v.shape) for k, v in global_model.state_dict().items()}

    round_payloads: list[list[bytes]] = []
    round_dl_sizes: list[int] = []
    round_model_hashes: list[bytes] = []
    acc_history = []

    print(f"\nTraining AQ-PQFL base trajectory ({num_rounds} rounds, {num_clients} clients)...")
    for _rnd in range(1, num_rounds + 1):
        round_model_hashes.append(compute_model_digest(global_model))
        round_dl_sizes.append(
            len(compress_gradients(global_model.state_dict(), top_k_ratio=1.0, quantize_int8=False))
        )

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
            round_deltas.append(decompress_gradients(blob, expected_shapes=expected_shapes))

        new_state = global_model.state_dict()
        for k in new_state:
            avg_delta = sum(float(client_weights[cid]) * round_deltas[cid][k] for cid in range(num_clients))
            new_state[k] = new_state[k] + avg_delta
        global_model.load_state_dict(new_state)

        acc_history.append(round(evaluate_global(global_model, test_loader), 2))
        round_payloads.append(payloads_r)

    return round_payloads, round_dl_sizes, round_model_hashes, acc_history


def evaluate_rotation_interval(
    k_val: int | str,
    round_payloads: list[list[bytes]],
    round_dl_sizes: list[int],
    round_model_hashes: list[bytes],
    final_acc: float,
    num_rounds: int,
    num_clients: int,
) -> dict:
    interval = None if k_val == "static" else int(k_val)
    agents = [
        PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=interval, client_id=f"client-{i}")
        for i in range(num_clients)
    ]
    signers = [MLDSASigner("ML-DSA-65") for _ in range(num_clients)]
    registry = {f"client-{i}": signers[i].public_key for i in range(num_clients)}

    ledger = ByteLedger()
    handshakes = 0
    total_fragments = 0
    total_energy_mj = 0.0
    total_crypto_ms = 0.0

    for rnd_idx, payloads_r in enumerate(round_payloads):
        rnd = rnd_idx + 1
        dl_bytes = round_dl_sizes[rnd_idx]
        m_hash = round_model_hashes[rnd_idx]
        for cid, blob in enumerate(payloads_r):
            res = agents[cid].encrypt_payload(
                blob, client_id=f"client-{cid}", round_num=rnd, model_hash=m_hash
            )
            sig, sign_ms = signers[cid].sign_packet(res["header_bytes"], res["nonce"], res["ciphertext"])
            ok, verify_ms = MLDSASigner.verify_packet(
                res["header_bytes"], res["nonce"], res["ciphertext"], sig, registry[f"client-{cid}"]
            )
            assert ok
            recovered = agents[cid].decrypt_payload(
                res["packet_bytes"],
                expected_client_id=f"client-{cid}",
                expected_round=rnd,
                expected_model_hash=m_hash,
            )
            assert recovered == blob

            entry = ledger.add(
                uplink_payload_bytes=len(blob),
                downlink_model_bytes=dl_bytes,
                kem_handshake_bytes=res["handshake_bytes"],
                dsa_signature_bytes=len(sig),
                aead_framing_bytes=res["framing_bytes"],
            )
            radio = profile_iot_radio(entry["total_wire_bytes"], mtu_bytes=127)
            if res["did_rekey"]:
                handshakes += 1
            total_fragments += radio["mtu_fragments"]
            total_energy_mj += radio["radio_energy_mj"]
            total_crypto_ms += res["crypto_ms"] + sign_ms + verify_ms

    exposure_rounds = num_rounds if k_val == "static" else min(int(k_val), num_rounds)
    exposure_label = f"∞ ({num_rounds}+)" if k_val == "static" else str(exposure_rounds)
    kem_share_total_pct = (ledger.kem_handshake_bytes / ledger.total_wire_bytes) * 100.0
    uplink_only = ledger.uplink_payload_bytes + ledger.kem_handshake_bytes + ledger.dsa_signature_bytes + ledger.aead_framing_bytes
    kem_share_uplink_pct = (ledger.kem_handshake_bytes / uplink_only) * 100.0

    return {
        "k_label": str(k_val),
        "exposure_rounds": exposure_rounds,
        "exposure_label": exposure_label,
        "handshakes": handshakes,
        "ledger": ledger,
        "mtu_fragments": total_fragments,
        "energy_mj": round(total_energy_mj, 2),
        "kem_share_uplink_pct": round(kem_share_uplink_pct, 2),
        "kem_share_total_pct": round(kem_share_total_pct, 2),
        "crypto_ms": round(total_crypto_ms, 2),
        "final_accuracy": final_acc,
    }


def plot_rotation_sweep(rows: list[dict], dataset: str, alpha: float, num_clients: int, num_rounds: int):
    labels = [r["k_label"] for r in rows]
    x = np.arange(len(labels))
    policy_idx = next(i for i, r in enumerate(rows) if r["k_label"] == str(POLICY_K))

    handshake_kb = np.array([r["ledger"].as_kb_dict()["kem_kb"] for r in rows])
    dsa_kb = np.array([r["ledger"].as_kb_dict()["dsa_kb"] for r in rows])
    kem_up_pct = np.array([r["kem_share_uplink_pct"] for r in rows])
    kem_tot_pct = np.array([r["kem_share_total_pct"] for r in rows])
    exposure = np.array([r["exposure_rounds"] for r in rows], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel 1: ML-KEM-768 handshake KB vs ML-DSA-65 signature KB (shows DSA dominates!)
    bar_colors = ["#0d9488" if i == policy_idx else "#64748b" for i in range(len(rows))]
    bar_colors[-1] = "#94a3b8"
    bars = axes[0].bar(x, handshake_kb, color=bar_colors, edgecolor="black", linewidth=0.5, label="ML-KEM-768 Handshake")
    axes[0].axhline(dsa_kb[0], color="#f59e0b", linestyle="--", linewidth=2, label=f"ML-DSA-65 Signatures ({dsa_kb[0]:.0f} KB)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_xlabel("Key-Rotation Interval K (rounds)")
    axes[0].set_ylabel("Crypto Wire Data (KB)")
    axes[0].set_title("ML-KEM-768 Handshake vs. ML-DSA-65 Sigs")
    axes[0].set_ylim(0, max(dsa_kb[0], handshake_kb.max()) * 1.2)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    for idx, bar in enumerate(bars):
        tag = " (policy)" if idx == policy_idx else ""
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + dsa_kb[0] * 0.02,
            f"{handshake_kb[idx]:.1f}{tag}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold" if idx == policy_idx else "normal",
        )

    # Panel 2: Exposure Window vs KEM Share of Uplink (%) & Total Traffic (%)
    finite_mask = np.array([r["k_label"] != "static" for r in rows])
    axes[1].plot(exposure[finite_mask], kem_up_pct[finite_mask], color="#0f766e", marker="o", linewidth=2, label="KEM % of Uplink")
    axes[1].plot(exposure[finite_mask], kem_tot_pct[finite_mask], color="#1d4ed8", marker="s", linewidth=2, linestyle="--", label="KEM % of Total (incl. DL)")
    axes[1].scatter([exposure[policy_idx]], [kem_up_pct[policy_idx]], color="#f59e0b", edgecolor="black", marker="*", s=240, zorder=6, label=f"Policy Choice K={POLICY_K}")
    axes[1].scatter([exposure[~finite_mask][0]], [kem_up_pct[~finite_mask][0]], color="#dc2626", marker="X", s=100, zorder=5, label="Static (unbounded exposure)")
    axes[1].set_xlabel("Key-Compromise Exposure Window (rounds)")
    axes[1].set_ylabel("ML-KEM-768 Share (%)")
    axes[1].set_title("Exposure Policy vs. Handshake Share")
    axes[1].set_xlim(0.2, exposure.max() + 2.2)
    axes[1].set_ylim(-0.8, kem_up_pct.max() + 2.5)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=7.5)

    # Panel 3: Share of total bidirectional traffic at Policy K=5 (pie/bar showing reality)
    pol = rows[policy_idx]["ledger"].as_kb_dict()
    comp_labels = ["Downlink\nModel", "Uplink\nPayload", "ML-DSA-65\nSig", "AEAD+\nHeader", "ML-KEM-768\nHS"]
    comp_vals = [pol["downlink_kb"], pol["uplink_kb"], pol["dsa_kb"], pol["aead_kb"], pol["kem_kb"]]
    comp_cols = ["#94a3b8", "#0d9488", "#f59e0b", "#1d4ed8", "#dc2626"]
    b3 = axes[2].bar(comp_labels, comp_vals, color=comp_cols, edgecolor="#0f172a", linewidth=0.5)
    axes[2].set_ylabel("Wire Data (KB)")
    axes[2].set_title(f"Exact Traffic Breakdown at K={POLICY_K} (20 rounds)")
    axes[2].set_ylim(0, max(comp_vals) * 1.2)
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].tick_params(axis="x", labelsize=8)
    total_pol = sum(comp_vals)
    for bar, v in zip(b3, comp_vals):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(comp_vals) * 0.02,
            f"{v:,.0f} KB\n({v/total_pol*100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )

    fig.suptitle(
        f"ML-KEM-768 Key-Rotation Policy Sweep — {dataset.upper()} (α={alpha}, {num_clients} clients, "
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
    round_payloads, round_dl_sizes, round_model_hashes, acc_history = collect_compressed_rounds(
        dataset=args.dataset,
        alpha=args.alpha,
        num_clients=args.clients,
        num_rounds=args.rounds,
        top_k_ratio=args.top_k,
    )
    final_acc = acc_history[-1]

    rows = [
        evaluate_rotation_interval(
            k_val, round_payloads, round_dl_sizes, round_model_hashes, final_acc, args.rounds, args.clients
        )
        for k_val in ROTATION_INTERVALS
    ]

    with open("rotation_sweep.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["K", "Exposure Window (rounds)", "Handshakes"]
            + ACCOUNTING_CSV_COLUMNS
            + ["KEM Share of Uplink (%)", "KEM Share of Total (%)", "MTU Fragments (127B)", "Radio Energy (mJ)", "Total Crypto Time (ms)", "Final Accuracy (%)", "Policy Selection"]
        )
        for r in rows:
            writer.writerow(
                [r["k_label"], r["exposure_label"], r["handshakes"]]
                + r["ledger"].as_kb_row()
                + [
                    r["kem_share_uplink_pct"],
                    r["kem_share_total_pct"],
                    r["mtu_fragments"],
                    r["energy_mj"],
                    r["crypto_ms"],
                    r["final_accuracy"],
                    "policy-choice" if r["k_label"] == str(POLICY_K) else "",
                ]
            )

    print("\n" + "=" * 136)
    print(
        f"{'K':<8} | {'Exposure':<9} | {'HS':>4} | {'Up KB':>7} | {'Down KB':>9} | {'KEM KB':>6} | "
        f"{'DSA KB':>6} | {'AEAD KB':>7} | {'Total KB':>9} | {'KEM% Up':>7} | {'KEM% Tot':>8} | {'Energy mJ':>9}"
    )
    print("-" * 136)
    for r in rows:
        l = r["ledger"].as_kb_dict()
        tag = "  <-- policy" if r["k_label"] == str(POLICY_K) else ""
        print(
            f"{r['k_label']:<8} | {r['exposure_label']:<9} | {r['handshakes']:>4d} | {l['uplink_kb']:>7.2f} | "
            f"{l['downlink_kb']:>9.2f} | {l['kem_kb']:>6.2f} | {l['dsa_kb']:>6.2f} | {l['aead_kb']:>7.2f} | "
            f"{l['total_kb']:>9.2f} | {r['kem_share_uplink_pct']:>6.2f}% | {r['kem_share_total_pct']:>7.2f}% | "
            f"{r['energy_mj']:>9.2f}{tag}"
        )
    print("=" * 136)

    plot_rotation_sweep(rows, args.dataset, args.alpha, args.clients, args.rounds)
    print("Saved rotation_sweep.csv and rotation_sweep.png")


if __name__ == "__main__":
    main()
