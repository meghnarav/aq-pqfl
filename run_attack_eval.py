"""
Normal vs. With Attack Security Evaluation for AQ-PQFL.

Compares apples-to-apples (both use `zlib` compression and identical downlink
global model broadcast accounting via shared `ByteLedger`):
  1. Classical / Unauthenticated FL (X25519 + Float32+zlib, no ML-DSA-65 signatures)
  2. AQ-PQFL (ML-KEM-768 K=5 + HKDF + AEAD AAD + ML-DSA-65 + Sorted-Delta Top-K + INT8 + zlib)

Under:
  - Normal: All benign clients running standard non-IID federated learning.
  - Attack: A rogue client attempts to inject a `-5x` sign-flipped gradient update
    every round; `ML-DSA-65` verification rejects every unauthenticated attempt.

Outputs: attack_comparison.csv, attack_comparison.png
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
from pqc_crypto import ClassicalECDHManager, MLDSASigner, PQCSessionManager
from run_benchmark import compute_model_digest, evaluate_global, train_local_client


def craft_poisoned_update(benign_deltas: list[dict], scale: float = 5.0) -> dict:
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
    expected_shapes = {k: tuple(v.shape) for k, v in global_model.state_dict().items()}

    pqc_agents: list[PQCSessionManager] = []
    ecdh_agents: list[ClassicalECDHManager] = []
    rogue_pqc: PQCSessionManager | None = None
    rogue_ecdh: ClassicalECDHManager | None = None
    signers: list[MLDSASigner] = []
    registry: dict[str, bytes] = {}
    rogue_signer: MLDSASigner | None = None

    if arch == "classical_unauth":
        ecdh_agents = [ClassicalECDHManager() for _ in range(num_clients)]
        rogue_ecdh = ClassicalECDHManager()
    elif arch == "aq_pqfl_mldsa":
        pqc_agents = [
            PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=5, client_id=f"client-{i}")
            for i in range(num_clients)
        ]
        rogue_pqc = PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=5, client_id="client-0")
        signers = [MLDSASigner("ML-DSA-65") for _ in range(num_clients)]
        registry = {f"client-{i}": signers[i].public_key for i in range(num_clients)}
        rogue_signer = MLDSASigner("ML-DSA-65")
    else:
        raise ValueError(f"Unknown arch: {arch}")

    rounds = []
    acc_history = []
    malicious_attempted = 0
    malicious_rejected = 0
    malicious_accepted = 0
    ledger = ByteLedger()
    total_energy_mj = 0.0
    total_crypto_ms = 0.0

    for rnd in range(1, num_rounds + 1):
        benign_deltas_raw = []
        accepted_deltas = []
        accepted_weights = []
        model_digest = compute_model_digest(global_model)
        dl_blob_len = len(compress_gradients(global_model.state_dict(), top_k_ratio=1.0, quantize_int8=False))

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
                crypto_res = pqc_agents[cid].encrypt_payload(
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
                entry = ledger.add(
                    uplink_payload_bytes=len(payload),
                    downlink_model_bytes=dl_blob_len,
                    kem_handshake_bytes=crypto_res["handshake_bytes"],
                    dsa_signature_bytes=len(sig),
                    aead_framing_bytes=crypto_res["framing_bytes"],
                )
                total_crypto_ms += crypto_res["crypto_ms"] + sign_ms + verify_ms

                if valid:
                    decrypted = pqc_agents[cid].decrypt_payload(
                        crypto_res["packet_bytes"],
                        expected_client_id=f"client-{cid}",
                        expected_round=rnd,
                        expected_model_hash=model_digest,
                    )
                    accepted_deltas.append(decompress_gradients(decrypted, expected_shapes=expected_shapes))
                    accepted_weights.append(float(benign_weights[cid]))
            else:
                payload = compress_gradients(delta, top_k_ratio=1.0, quantize_int8=False)
                crypto_res = ecdh_agents[cid].encrypt_payload(payload)
                entry = ledger.add(
                    uplink_payload_bytes=len(payload),
                    downlink_model_bytes=dl_blob_len,
                    kem_handshake_bytes=crypto_res["handshake_bytes"],
                    dsa_signature_bytes=0,
                    aead_framing_bytes=crypto_res["framing_bytes"],
                )
                total_crypto_ms += crypto_res["crypto_ms"]
                accepted_deltas.append(decompress_gradients(payload, expected_shapes=expected_shapes))
                accepted_weights.append(float(benign_weights[cid]))

            radio = profile_iot_radio(entry["total_wire_bytes"], mtu_bytes=127)
            total_energy_mj += radio["radio_energy_mj"]

        if attack:
            malicious_attempted += 1
            poisoned_delta = craft_poisoned_update(benign_deltas_raw, scale=attack_scale)

            if arch == "aq_pqfl_mldsa":
                assert rogue_pqc is not None and rogue_signer is not None
                p_payload = compress_gradients(poisoned_delta, top_k_ratio=top_k_ratio, quantize_int8=True)
                p_crypto = rogue_pqc.encrypt_payload(
                    p_payload, client_id="client-0", round_num=rnd, model_hash=model_digest
                )
                p_sig, p_sign_ms = rogue_signer.sign_packet(
                    p_crypto["header_bytes"], p_crypto["nonce"], p_crypto["ciphertext"]
                )
                valid, p_verify_ms = MLDSASigner.verify_packet(
                    p_crypto["header_bytes"],
                    p_crypto["nonce"],
                    p_crypto["ciphertext"],
                    p_sig,
                    registry["client-0"],
                )
                p_entry = ledger.add(
                    uplink_payload_bytes=len(p_payload),
                    downlink_model_bytes=0,
                    kem_handshake_bytes=p_crypto["handshake_bytes"],
                    dsa_signature_bytes=len(p_sig),
                    aead_framing_bytes=p_crypto["framing_bytes"],
                )
                total_crypto_ms += p_crypto["crypto_ms"] + p_sign_ms + p_verify_ms

                if valid:
                    malicious_accepted += 1
                    accepted_deltas.append(decompress_gradients(rogue_pqc.decrypt_payload(p_crypto["packet_bytes"]), expected_shapes=expected_shapes))
                    accepted_weights.append(1.0 / (num_clients + 1))
                else:
                    malicious_rejected += 1
            else:
                assert rogue_ecdh is not None
                p_payload = compress_gradients(poisoned_delta, top_k_ratio=1.0, quantize_int8=False)
                p_crypto = rogue_ecdh.encrypt_payload(p_payload)
                p_entry = ledger.add(
                    uplink_payload_bytes=len(p_payload),
                    downlink_model_bytes=0,
                    kem_handshake_bytes=p_crypto["handshake_bytes"],
                    dsa_signature_bytes=0,
                    aead_framing_bytes=p_crypto["framing_bytes"],
                )
                total_crypto_ms += p_crypto["crypto_ms"]
                malicious_accepted += 1
                accepted_deltas.append(decompress_gradients(p_payload, expected_shapes=expected_shapes))
                accepted_weights.append(1.0 / num_clients)

            p_radio = profile_iot_radio(p_entry["total_wire_bytes"], mtu_bytes=127)
            total_energy_mj += p_radio["radio_energy_mj"]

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
        "ledger": ledger,
        "energy_mj": round(total_energy_mj, 2),
        "crypto_ms": round(total_crypto_ms, 2),
    }


def plot_attack_comparison(results: list[dict], dataset: str, alpha: float, num_clients: int, num_rounds: int, attack_scale: float):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    by_key = {(r["scenario"], r["arch"]): r for r in results}

    style_map = {
        ("normal", "classical_unauth"): ("Classical Unauth (Normal)", "#64748b", "--", "o"),
        ("attack", "classical_unauth"): ("Classical Unauth (Attack)", "#dc2626", "-", "s"),
        ("normal", "aq_pqfl_mldsa"): ("AQ-PQFL + ML-DSA-65 (Normal)", "#0ea5e9", "--", "^"),
        ("attack", "aq_pqfl_mldsa"): ("AQ-PQFL + ML-DSA-65 (Attack)", "#0d9488", "-", "D"),
    }

    for key, (label, color, ls, marker) in style_map.items():
        if key in by_key:
            r = by_key[key]
            axes[0].plot(r["rounds"], r["acc_history"], label=label, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=1.8)
    axes[0].set_title("Global Accuracy (%) — Normal vs. Attack")
    axes[0].set_xlabel("Federated Round")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=7.5)

    present = [(k, lbl) for k, lbl in [("classical_unauth", "Classical\nUnauth FL"), ("aq_pqfl_mldsa", "AQ-PQFL +\nML-DSA-65")] if ("attack", k) in by_key]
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
            axes[1].text(i, rej + acc + num_rounds * 0.03, f"{rej} rej / {acc} acc", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    short_labels = {
        ("normal", "classical_unauth"): "Classical\nUnauth\n(Normal)",
        ("attack", "classical_unauth"): "Classical\nUnauth\n(Attack)",
        ("normal", "aq_pqfl_mldsa"): "AQ-PQFL +\nML-DSA-65\n(Normal)",
        ("attack", "aq_pqfl_mldsa"): "AQ-PQFL +\nML-DSA-65\n(Attack)",
    }
    eav_items = [(key, short_labels[key]) for key in style_map if key in by_key]
    ex = np.arange(len(eav_items))
    # Stacked bidirectional wire exposure (shows uplink savings vs downlink dominance)
    comp_specs = [
        ("downlink_kb", "Downlink Model", "#94a3b8"),
        ("uplink_kb", "Uplink Payload", "#0d9488"),
        ("dsa_kb", "ML-DSA-65 Sig", "#f59e0b"),
        ("kem_kb", "ML-KEM-768 HS", "#dc2626"),
        ("aead_kb", "AEAD+Header", "#1d4ed8"),
    ]
    bottom = np.zeros(len(eav_items))
    for field, lbl, col in comp_specs:
        vals = np.array([by_key[k]["ledger"].as_kb_dict()[field] for k, _ in eav_items])
        axes[2].bar(ex, vals, bottom=bottom, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        bottom += vals
    for i, total in enumerate(bottom):
        axes[2].text(i, total + bottom.max() * 0.02, f"{total:,.0f} KB", ha="center", va="bottom", fontsize=7.5)
    axes[2].set_xticks(ex)
    axes[2].set_xticklabels([lbl for _, lbl in eav_items], fontsize=7.8)
    axes[2].set_ylabel("Total Bidirectional Wire Data (KB)")
    axes[2].set_title("Passive Eavesdropper Exposure (Full Wire)")
    axes[2].set_ylim(0, bottom.max() * 1.24)
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=6.8)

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
        "classical_unauth": "Classical / Unauth FL (X25519 + Float32+zlib)",
        "aq_pqfl_mldsa": "AQ-PQFL (ML-KEM-768 + ML-DSA-65 + Top-K + INT8 + zlib)",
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
        writer.writerow(
            [
                "Scenario",
                "Architecture",
                "Final Accuracy (%)",
                "Acc Delta vs Normal (%)",
                "Malicious Attempted",
                "Malicious Rejected",
                "Malicious Accepted",
                "Rejection Rate (%)",
            ]
            + ACCOUNTING_CSV_COLUMNS
            + ["Total Energy (mJ)", "Total Crypto Time (ms)"]
        )
        for r in results:
            delta_acc = round(r["final_accuracy"] - normal_acc[r["arch"]], 2) if r["arch"] in normal_acc else 0.0
            writer.writerow(
                [
                    r["scenario"],
                    labels[r["arch"]],
                    r["final_accuracy"],
                    delta_acc,
                    r["malicious_attempted"],
                    r["malicious_rejected"],
                    r["malicious_accepted"],
                    r["rejection_rate_pct"],
                ]
                + r["ledger"].as_kb_row()
                + [r["energy_mj"], r["crypto_ms"]]
            )

    print("\n" + "=" * 144)
    print(
        f"{'Scenario':<7} | {'Architecture':<55} | {'Acc %':>6} | {'Rej/Att':>7} | "
        f"{'Up KB':>7} | {'Down KB':>9} | {'KEM KB':>6} | {'DSA KB':>6} | {'AEAD KB':>7} | {'Total KB':>9}"
    )
    print("-" * 144)
    for r in results:
        l = r["ledger"].as_kb_dict()
        print(
            f"{r['scenario'].upper():<7} | {labels[r['arch']]:<55} | {r['final_accuracy']:>6.2f} | "
            f"{r['malicious_rejected']:>3d}/{r['malicious_attempted']:<3d} | {l['uplink_kb']:>7.2f} | "
            f"{l['downlink_kb']:>9.2f} | {l['kem_kb']:>6.2f} | {l['dsa_kb']:>6.2f} | {l['aead_kb']:>7.2f} | {l['total_kb']:>9.2f}"
        )
    print("=" * 144)

    plot_attack_comparison(results, args.dataset, args.alpha, args.clients, args.rounds, args.attack_scale)
    print("Saved attack_comparison.csv and attack_comparison.png")


if __name__ == "__main__":
    main()
