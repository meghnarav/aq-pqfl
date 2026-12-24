"""
Normal vs. With Attack Evaluation for AQ-PQFL.

Compares:
  1. Classical / Unauthenticated FL (X25519 + AES-256-GCM + Float32, no update signatures)
  2. Proposed AQ-PQFL (Cached ML-KEM-768 + AES-256-GCM + ML-DSA-65 auth + Top-K + INT8)

Under:
  - Normal: All benign clients running standard non-IID federated learning.
  - Attack: A rogue/unauthenticated client injects a scaled sign-flipped gradient update
    every round while a passive eavesdropper records total ciphertext volume on the wire.

Outputs attack_comparison.csv and attack_comparison.png.
"""

import argparse
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model_and_data import load_federated_dataset, print_distribution_summary
from pqc_crypto import ClassicalECDHManager, MLDSASigner, PQCSessionManager
from compression import (
    compress_gradients,
    decompress_gradients,
    profile_iot_radio,
    serialize_raw_gradients,
)
from run_benchmark import evaluate_global, train_local_client


def craft_poisoned_update(benign_deltas: list[dict], scale: float = 5.0) -> dict:
    """
    Sign-flipping gradient poisoning attack: pushes the global model opposite
    to the benign update direction with amplified magnitude.
    """
    poisoned = {}
    for k in benign_deltas[0]:
        mean_benign = torch.stack([d[k] for d in benign_deltas], dim=0).mean(dim=0)
        poisoned[k] = -scale * mean_benign
    return poisoned


def run_scenario(
    arch: str,
    attack: bool,
    dataset: str = "mnist",
    alpha: float = 0.5,
    num_clients: int = 8,
    num_rounds: int = 15,
    attack_scale: float = 5.0,
    top_k_ratio: float = 0.20,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load_federated_dataset(
        dataset=dataset, num_clients=num_clients, alpha=alpha, seed=seed
    )
    client_loaders = data["client_loaders"]
    test_loader = data["test_loader"]
    benign_weights = np.array([len(loader.dataset) for loader in client_loaders], dtype=np.float64)
    benign_weights /= benign_weights.sum()
    global_model = data["model_fn"]()

    if arch == "classical_unauth":
        crypto_agents = [ClassicalECDHManager() for _ in range(num_clients)]
        rogue_crypto = ClassicalECDHManager()
        signers = None
        registry = None
        rogue_signer = None
    elif arch == "aq_pqfl_mldsa":
        crypto_agents = [PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=5) for _ in range(num_clients)]
        rogue_crypto = PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=5)
        signers = [MLDSASigner("ML-DSA-65") for _ in range(num_clients)]
        registry = {f"client-{i}": signers[i].public_key for i in range(num_clients)}
        # Rogue attacker possesses an unregistered ML-DSA-65 keypair (impersonation attempt)
        rogue_signer = MLDSASigner("ML-DSA-65")
    else:
        raise ValueError(f"Unknown arch: {arch}")

    rounds = []
    acc_history = []
    malicious_attempted = 0
    malicious_rejected = 0
    malicious_accepted = 0
    eavesdropped_bytes = 0
    sig_overhead_bytes = 0
    total_energy_mj = 0.0
    total_crypto_ms = 0.0

    for rnd in range(1, num_rounds + 1):
        benign_deltas_raw = []
        accepted_deltas = []
        accepted_weights = []

        for cid in range(num_clients):
            delta = train_local_client(
                global_model,
                client_loaders[cid],
                epochs=data["local_epochs"],
                lr=data["lr"],
            )
            benign_deltas_raw.append(delta)

            if arch == "aq_pqfl_mldsa":
                payload = compress_gradients(delta, top_k_ratio=top_k_ratio, quantize_int8=True)
                crypto_res = crypto_agents[cid].encrypt_payload(payload)
                sig, sign_ms = signers[cid].sign(crypto_res["packet_bytes"])
                claimed_id = f"client-{cid}"
                valid, verify_ms = MLDSASigner.verify(
                    crypto_res["packet_bytes"], sig, registry[claimed_id], sig_alg="ML-DSA-65"
                )
                wire_bytes = crypto_res["total_wire_bytes"] + len(sig)
                sig_overhead_bytes += len(sig)
                total_crypto_ms += crypto_res["crypto_ms"] + sign_ms + verify_ms

                if valid:
                    decrypted = crypto_agents[cid].decrypt_payload(crypto_res["packet_bytes"])
                    accepted_deltas.append(decompress_gradients(decrypted))
                    accepted_weights.append(float(benign_weights[cid]))
            else:
                payload = serialize_raw_gradients(delta)
                crypto_res = crypto_agents[cid].encrypt_payload(payload)
                wire_bytes = crypto_res["total_wire_bytes"]
                total_crypto_ms += crypto_res["crypto_ms"]
                accepted_deltas.append(delta)
                accepted_weights.append(float(benign_weights[cid]))

            radio = profile_iot_radio(wire_bytes, mtu_bytes=127)
            eavesdropped_bytes += wire_bytes
            total_energy_mj += radio["radio_energy_mj"]

        # Optional rogue/unauthenticated client poisoning attempt
        if attack:
            malicious_attempted += 1
            poisoned_delta = craft_poisoned_update(benign_deltas_raw, scale=attack_scale)

            if arch == "aq_pqfl_mldsa":
                p_payload = compress_gradients(poisoned_delta, top_k_ratio=top_k_ratio, quantize_int8=True)
                p_crypto = rogue_crypto.encrypt_payload(p_payload)
                # Attacker tries to spoof client-0 using an unregistered keypair
                p_sig, p_sign_ms = rogue_signer.sign(p_crypto["packet_bytes"])
                valid, p_verify_ms = MLDSASigner.verify(
                    p_crypto["packet_bytes"], p_sig, registry["client-0"], sig_alg="ML-DSA-65"
                )
                p_wire_bytes = p_crypto["total_wire_bytes"] + len(p_sig)
                sig_overhead_bytes += len(p_sig)
                total_crypto_ms += p_crypto["crypto_ms"] + p_sign_ms + p_verify_ms

                if valid:
                    malicious_accepted += 1
                    accepted_deltas.append(decompress_gradients(rogue_crypto.decrypt_payload(p_crypto["packet_bytes"])))
                    accepted_weights.append(1.0 / (num_clients + 1))
                else:
                    malicious_rejected += 1
            else:
                p_payload = serialize_raw_gradients(poisoned_delta)
                p_crypto = rogue_crypto.encrypt_payload(p_payload)
                p_wire_bytes = p_crypto["total_wire_bytes"]
                total_crypto_ms += p_crypto["crypto_ms"]
                # Unauthenticated FL accepts the spoofed update directly
                malicious_accepted += 1
                accepted_deltas.append(poisoned_delta)
                # Attacker contributes equal client-level weight in unauthenticated FedAvg
                accepted_weights.append(1.0 / num_clients)

            p_radio = profile_iot_radio(p_wire_bytes, mtu_bytes=127)
            eavesdropped_bytes += p_wire_bytes
            total_energy_mj += p_radio["radio_energy_mj"]

        # Weighted FedAvg aggregation over accepted updates
        w_arr = np.array(accepted_weights, dtype=np.float64)
        w_arr /= w_arr.sum()
        new_state = global_model.state_dict()
        for k in new_state:
            avg_delta = sum(float(w_arr[i]) * accepted_deltas[i][k] for i in range(len(accepted_deltas)))
            new_state[k] = new_state[k] + avg_delta
        global_model.load_state_dict(new_state)

        acc = evaluate_global(global_model, test_loader)
        rounds.append(rnd)
        acc_history.append(round(acc, 2))

    rejection_rate = (malicious_rejected / malicious_attempted * 100.0) if malicious_attempted else 0.0
    return {
        "scenario": "attack" if attack else "normal",
        "arch": arch,
        "rounds": rounds,
        "acc_history": acc_history,
        "final_accuracy": acc_history[-1],
        "malicious_attempted": malicious_attempted,
        "malicious_rejected": malicious_rejected,
        "malicious_accepted": malicious_accepted,
        "rejection_rate_pct": round(rejection_rate, 1),
        "eavesdropped_kb": round(eavesdropped_bytes / 1024.0, 2),
        "sig_overhead_kb": round(sig_overhead_bytes / 1024.0, 2),
        "energy_mj": round(total_energy_mj, 2),
        "crypto_ms": round(total_crypto_ms, 2),
    }


def plot_attack_comparison(results: list[dict], dataset: str, alpha: float, num_clients: int, num_rounds: int, attack_scale: float):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))
    by_key = {(r["scenario"], r["arch"]): r for r in results}

    style_map = {
        ("normal", "classical_unauth"): ("Classical Unauth (Normal)", "#64748b", "--", "o"),
        ("attack", "classical_unauth"): ("Classical Unauth (Attack)", "#dc2626", "-", "s"),
        ("normal", "aq_pqfl_mldsa"): ("AQ-PQFL + ML-DSA-65 (Normal)", "#0ea5e9", "--", "^"),
        ("attack", "aq_pqfl_mldsa"): ("AQ-PQFL + ML-DSA-65 (Attack)", "#0d9488", "-", "D"),
    }

    # Panel 1: Accuracy over rounds
    for key, (label, color, ls, marker) in style_map.items():
        if key in by_key:
            r = by_key[key]
            axes[0].plot(
                r["rounds"],
                r["acc_history"],
                label=label,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=4.5,
                linewidth=1.8,
            )
    axes[0].set_title("Global Accuracy (%) — Normal vs. Attack")
    axes[0].set_xlabel("Federated Round")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=7.5)

    # Panel 2: Malicious Updates Accepted vs. Rejected (Attack scenario)
    attack_archs = [
        ("classical_unauth", "Classical\nUnauth FL"),
        ("aq_pqfl_mldsa", "AQ-PQFL +\nML-DSA-65"),
    ]
    present = [(k, lbl) for k, lbl in attack_archs if ("attack", k) in by_key]
    if present:
        x = np.arange(len(present))
        rejected = [by_key[("attack", k)]["malicious_rejected"] for k, _ in present]
        accepted = [by_key[("attack", k)]["malicious_accepted"] for k, _ in present]
        axes[1].bar(x, rejected, color="#0d9488", label="Rejected", edgecolor="black", linewidth=0.5)
        axes[1].bar(x, accepted, bottom=rejected, color="#dc2626", label="Accepted (Poisoned)", edgecolor="black", linewidth=0.5)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([lbl for _, lbl in present])
        axes[1].set_ylabel("Rogue Update Attempts")
        axes[1].set_title(f"Poisoned Updates (Sign-Flip -{attack_scale:.0f}×)")
        axes[1].set_ylim(0, num_rounds * 1.25)
        axes[1].grid(True, axis="y", alpha=0.3)
        axes[1].legend(loc="upper right", fontsize=8)
        for i, (rej, acc) in enumerate(zip(rejected, accepted)):
            axes[1].text(
                i,
                rej + acc + num_rounds * 0.03,
                f"{rej} rej / {acc} acc",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    else:
        axes[1].text(0.5, 0.5, "Run with --mode attack or both", ha="center", va="center")
        axes[1].set_axis_off()

    # Panel 3: Eavesdropped Ciphertext Volume (KB)
    short_labels = {
        ("normal", "classical_unauth"): "Classical\nUnauth\n(Normal)",
        ("attack", "classical_unauth"): "Classical\nUnauth\n(Attack)",
        ("normal", "aq_pqfl_mldsa"): "AQ-PQFL +\nML-DSA-65\n(Normal)",
        ("attack", "aq_pqfl_mldsa"): "AQ-PQFL +\nML-DSA-65\n(Attack)",
    }
    eav_items = [
        (key, short_labels[key], style_map[key][1])
        for key in style_map
        if key in by_key
    ]
    ex = np.arange(len(eav_items))
    eav_vals = [by_key[k]["eavesdropped_kb"] for k, _, _ in eav_items]
    bars = axes[2].bar(ex, eav_vals, color=[c for _, _, c in eav_items], edgecolor="black", linewidth=0.5)
    axes[2].set_xticks(ex)
    axes[2].set_xticklabels([lbl for _, lbl, _ in eav_items], fontsize=8)
    axes[2].set_ylabel("Eavesdropped Ciphertext (KB)")
    axes[2].set_title("Passive Eavesdropper Exposure (Wire KB)")
    axes[2].grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars, eav_vals):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(eav_vals) * 0.02,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.suptitle(
        f"Normal vs. Attack Security Evaluation — {dataset.upper()} (α={alpha}, "
        f"{num_clients} benign + 1 rogue attacker, {num_rounds} rounds)",
        fontsize=12,
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig("attack_comparison.png", dpi=200, bbox_inches="tight")


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL Normal vs. Attack Security Evaluation")
    parser.add_argument("--mode", type=str, default="both", choices=["normal", "attack", "both"])
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "synthetic"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--attack-scale", type=float, default=5.0)
    parser.add_argument("--top-k", type=float, default=0.20)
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

    scenarios = []
    if args.mode in ("normal", "both"):
        scenarios.append(False)
    if args.mode in ("attack", "both"):
        scenarios.append(True)

    archs = ["classical_unauth", "aq_pqfl_mldsa"]
    labels = {
        "classical_unauth": "Classical / Unauth FL (X25519 + Float32)",
        "aq_pqfl_mldsa": "AQ-PQFL (ML-KEM-768 + ML-DSA-65 + Top-K + INT8)",
    }

    results = []
    for attack in scenarios:
        tag = "ATTACK" if attack else "NORMAL"
        for arch in archs:
            print(f"\nRunning [{tag}] {labels[arch]}...")
            results.append(
                run_scenario(
                    arch=arch,
                    attack=attack,
                    dataset=args.dataset,
                    alpha=args.alpha,
                    num_clients=args.clients,
                    num_rounds=args.rounds,
                    attack_scale=args.attack_scale,
                    top_k_ratio=args.top_k,
                )
            )

    normal_acc = {r["arch"]: r["final_accuracy"] for r in results if r["scenario"] == "normal"}

    with open("attack_comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Scenario",
            "Architecture",
            "Final Accuracy (%)",
            "Acc Delta vs Normal (%)",
            "Malicious Attempted",
            "Malicious Rejected",
            "Malicious Accepted",
            "Rejection Rate (%)",
            "Eavesdropped Ciphertext (KB)",
            "ML-DSA-65 Overhead (KB)",
            "Total Energy (mJ)",
            "Total Crypto Time (ms)",
        ])
        for r in results:
            delta_acc = round(r["final_accuracy"] - normal_acc[r["arch"]], 2) if r["arch"] in normal_acc else 0.0
            writer.writerow([
                r["scenario"],
                labels[r["arch"]],
                r["final_accuracy"],
                delta_acc,
                r["malicious_attempted"],
                r["malicious_rejected"],
                r["malicious_accepted"],
                r["rejection_rate_pct"],
                r["eavesdropped_kb"],
                r["sig_overhead_kb"],
                r["energy_mj"],
                r["crypto_ms"],
            ])

    print("\n" + "=" * 124)
    print(
        f"{'Scenario':<8} | {'Architecture':<48} | {'Acc %':>6} | {'Rej/Att':>7} | "
        f"{'Accepted':>8} | {'Eavesdrop KB':>12} | {'Sig KB':>7} | {'Energy mJ':>10}"
    )
    print("-" * 124)
    for r in results:
        print(
            f"{r['scenario'].upper():<8} | {labels[r['arch']]:<48} | {r['final_accuracy']:>6.2f} | "
            f"{r['malicious_rejected']:>3d}/{r['malicious_attempted']:<3d} | "
            f"{r['malicious_accepted']:>8d} | {r['eavesdropped_kb']:>12.2f} | "
            f"{r['sig_overhead_kb']:>7.2f} | {r['energy_mj']:>10.2f}"
        )
    print("=" * 124)

    plot_attack_comparison(results, args.dataset, args.alpha, args.clients, args.rounds, args.attack_scale)
    print("Saved attack_comparison.csv and attack_comparison.png")


if __name__ == "__main__":
    main()
