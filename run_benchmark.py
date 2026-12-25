"""
Head-to-Head Byte-Budget Benchmark for AQ-PQFL Prototype.

Compares apples-to-apples (all baselines use `zlib` compression, `ML-DSA-65`
update signatures, explicit downlink model broadcast accounting, and shared
`ByteLedger` conservation checks):
  1. Classical ECDH (X25519) + Float32+zlib + ML-DSA-65
  2. Naive Per-Round ML-KEM-768 + Float32+zlib + ML-DSA-65
  3. Proposed AQ-PQFL (Cached ML-KEM-768 K=5 + Sorted-Delta Top-K + INT8 + zlib + ML-DSA-65)

Supports multi-seed runs via `--seeds` (e.g. `--seeds 42,123,2026`) and reports
accuracy as `mean ± SD`.
"""

import argparse
import copy
import csv
import hashlib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from accounting import ACCOUNTING_CSV_COLUMNS, ByteLedger
from compression import compress_gradients, decompress_gradients, profile_iot_radio
from model_and_data import load_federated_dataset, print_distribution_summary
from pqc_crypto import ClassicalECDHManager, MLDSASigner, PQCSessionManager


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


def compute_model_digest(model: nn.Module) -> bytes:
    h = hashlib.sha256()
    for _, v in model.state_dict().items():
        h.update(v.detach().cpu().numpy().astype(np.float32, copy=False).tobytes())
    return h.digest()


def run_experiment(
    mode: str,
    dataset: str = "mnist",
    alpha: float = 0.5,
    num_clients: int = 8,
    num_rounds: int = 15,
    seed: int = 42,
    downlink_mode: str = "float32",
):
    """
    Runs a single FL experiment.
    When `downlink_mode == "int8"`, the server broadcasts the INT8-quantized
    aggregated global update delta (`compress_gradients(agg_delta, 1.0, True)`)
    instead of full `Float32+zlib` weights after round 1. Late-joining or
    dropped clients that miss a round must fall back to a full snapshot.
    """
    if downlink_mode not in ("float32", "int8"):
        raise ValueError(f"Unsupported downlink_mode: {downlink_mode}")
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

    ecdh_agents: list[ClassicalECDHManager] = []
    pqc_agents: list[PQCSessionManager] = []

    if mode == "classical_ecdh":
        ecdh_agents = [ClassicalECDHManager() for _ in range(num_clients)]
    elif mode == "naive_pqc":
        pqc_agents = [
            PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=1, client_id=f"client-{i}")
            for i in range(num_clients)
        ]
    elif mode == "aq_pqfl":
        pqc_agents = [
            PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=5, client_id=f"client-{i}")
            for i in range(num_clients)
        ]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    signers = [MLDSASigner("ML-DSA-65") for _ in range(num_clients)]
    registry = {f"client-{i}": signers[i].public_key for i in range(num_clients)}

    total_ledger = ByteLedger()
    history = {
        "round": [],
        "accuracy": [],
        "wire_bytes": [],
        "uplink_bytes": [],
        "downlink_bytes": [],
        "mtu_fragments": [],
        "energy_mj": [],
        "air_latency_ms": [],
    }

    prev_agg_delta: dict[str, torch.Tensor] | None = None

    for rnd in range(1, num_rounds + 1):
        round_deltas = []
        round_ledger = ByteLedger()
        round_fragments = 0
        round_energy_mj = 0.0
        round_latency_ms = 0.0

        # Server broadcasts either full Float32+zlib snapshot or INT8-quantized
        # aggregated update delta (late-joining/dropped clients fall back to full snapshot).
        model_digest = compute_model_digest(global_model)
        if downlink_mode == "int8" and prev_agg_delta is not None:
            dl_blob = compress_gradients(prev_agg_delta, top_k_ratio=1.0, quantize_int8=True)
            dl_blob_len = len(dl_blob)
        else:
            dl_blob_len = len(compress_gradients(global_model.state_dict(), top_k_ratio=1.0, quantize_int8=False))

        for cid in range(num_clients):
            delta = train_local_client(
                global_model,
                client_loaders[cid],
                epochs=data["local_epochs"],
                lr=data["lr"],
            )

            if mode == "aq_pqfl":
                payload = compress_gradients(delta, top_k_ratio=0.20, quantize_int8=True)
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
                assert valid, "Benign signature failed verification"
                decrypted_blob = pqc_agents[cid].decrypt_payload(
                    crypto_res["packet_bytes"],
                    expected_client_id=f"client-{cid}",
                    expected_round=rnd,
                    expected_model_hash=model_digest,
                )
                recovered_delta = decompress_gradients(decrypted_blob, expected_shapes=expected_shapes)
            elif mode == "naive_pqc":
                payload = compress_gradients(delta, top_k_ratio=1.0, quantize_int8=False)
                crypto_res = pqc_agents[cid].encrypt_payload(
                    payload, force_rekey=True, client_id=f"client-{cid}", round_num=rnd, model_hash=model_digest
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
                assert valid, "Benign signature failed verification"
                decrypted_blob = pqc_agents[cid].decrypt_payload(
                    crypto_res["packet_bytes"],
                    expected_client_id=f"client-{cid}",
                    expected_round=rnd,
                    expected_model_hash=model_digest,
                )
                recovered_delta = decompress_gradients(decrypted_blob, expected_shapes=expected_shapes)
            else:  # classical_ecdh (apples-to-apples Float32+zlib + ML-DSA-65 signature)
                payload = compress_gradients(delta, top_k_ratio=1.0, quantize_int8=False)
                crypto_res = ecdh_agents[cid].encrypt_payload(payload)
                sig, sign_ms = signers[cid].sign(crypto_res["packet_bytes"])
                valid, verify_ms = MLDSASigner.verify(
                    crypto_res["packet_bytes"], sig, registry[f"client-{cid}"]
                )
                assert valid, "Benign signature failed verification"
                recovered_delta = decompress_gradients(payload, expected_shapes=expected_shapes)

            entry = round_ledger.add(
                uplink_payload_bytes=len(payload),
                downlink_model_bytes=dl_blob_len,
                kem_handshake_bytes=crypto_res["handshake_bytes"],
                dsa_signature_bytes=len(sig),
                aead_framing_bytes=crypto_res["framing_bytes"],
            )
            radio = profile_iot_radio(entry["total_wire_bytes"], mtu_bytes=127)
            round_fragments += radio["mtu_fragments"]
            round_energy_mj += radio["radio_energy_mj"]
            round_latency_ms += radio["air_latency_ms"] + crypto_res["crypto_ms"] + sign_ms + verify_ms
            round_deltas.append(recovered_delta)

        total_ledger.add_entry(round_ledger.as_bytes_dict())

        # Sample-weighted FedAvg aggregation
        new_state = global_model.state_dict()
        round_agg_delta: dict[str, torch.Tensor] = {}
        for k in new_state:
            avg_delta = sum(
                float(client_weights[cid]) * round_deltas[cid][k]
                for cid in range(num_clients)
            )
            round_agg_delta[k] = avg_delta
            new_state[k] = new_state[k] + avg_delta
        if downlink_mode == "int8":
            # Verify round-trip quantization error when clients apply the INT8 downlink delta
            q_dl = compress_gradients(round_agg_delta, top_k_ratio=1.0, quantize_int8=True)
            dec_dl = decompress_gradients(q_dl, expected_shapes=expected_shapes)
            prev_state = global_model.state_dict()
            for k in new_state:
                new_state[k] = prev_state[k] + dec_dl[k]
            prev_agg_delta = dec_dl
        global_model.load_state_dict(new_state)

        acc = evaluate_global(global_model, test_loader)
        history["round"].append(rnd)
        history["accuracy"].append(round(acc, 2))
        history["wire_bytes"].append(round_ledger.total_wire_bytes)
        history["uplink_bytes"].append(round_ledger.uplink_payload_bytes)
        history["downlink_bytes"].append(round_ledger.downlink_model_bytes)
        history["mtu_fragments"].append(round_fragments)
        history["energy_mj"].append(round(round_energy_mj, 2))
        history["air_latency_ms"].append(round(round_latency_ms, 2))

    history["ledger"] = total_ledger
    return history


def parse_seeds(raw: str) -> list[int]:
    seeds = [int(s.strip()) for s in raw.split(",") if s.strip()]
    if not seeds:
        raise ValueError("At least one seed must be provided")
    return seeds


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL Byte-Budget Federated Learning Benchmark")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "synthetic"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,123,2026",
        help="Comma-separated random seeds for mean ± SD reporting (default: 42,123,2026)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)

    preview = load_federated_dataset(
        dataset=args.dataset, num_clients=args.clients, alpha=args.alpha, seed=seeds[0]
    )
    print_distribution_summary(
        dataset_name=preview["name"],
        alpha=args.alpha,
        counts=preview["counts"],
        stats=preview["stats"],
        test_samples=preview["test_samples"],
    )

    modes = [
        ("classical_ecdh", "float32", "Classical ECDH + Float32+zlib + ML-DSA-65 (F32 DL)"),
        ("naive_pqc", "float32", "Naive ML-KEM-768 + Float32+zlib + ML-DSA-65 (F32 DL)"),
        ("aq_pqfl", "float32", "AQ-PQFL (ML-KEM K=5 + Top-K+INT8 + ML-DSA-65, F32 DL)"),
        ("classical_ecdh", "int8", "Classical ECDH + Float32+zlib + ML-DSA-65 (INT8 DL*)"),
        ("aq_pqfl", "int8", "AQ-PQFL (ML-KEM K=5 + Top-K+INT8 + ML-DSA-65, INT8 DL*)"),
    ]

    per_seed: dict[str, list[dict]] = {f"{k}_{dl}": [] for k, dl, _ in modes}
    for seed in seeds:
        print(f"\n--- Seed {seed} ---")
        for key, dl_mode, label in modes:
            print(f"  Running: {label}...")
            h = run_experiment(
                key,
                dataset=args.dataset,
                alpha=args.alpha,
                num_clients=args.clients,
                num_rounds=args.rounds,
                seed=seed,
                downlink_mode=dl_mode,
            )
            per_seed[f"{key}_{dl_mode}"].append(h)

    rows = []
    for key, dl_mode, label in modes:
        runs = per_seed[f"{key}_{dl_mode}"]
        final_accs = np.array([r["accuracy"][-1] for r in runs], dtype=np.float64)
        avg_ledger = ByteLedger(
            uplink_payload_bytes=int(round(np.mean([r["ledger"].uplink_payload_bytes for r in runs]))),
            downlink_model_bytes=int(round(np.mean([r["ledger"].downlink_model_bytes for r in runs]))),
            kem_handshake_bytes=int(round(np.mean([r["ledger"].kem_handshake_bytes for r in runs]))),
            dsa_signature_bytes=int(round(np.mean([r["ledger"].dsa_signature_bytes for r in runs]))),
            aead_framing_bytes=int(round(np.mean([r["ledger"].aead_framing_bytes for r in runs]))),
        )
        avg_frags = int(round(np.mean([sum(r["mtu_fragments"]) for r in runs])))
        avg_energy = round(float(np.mean([sum(r["energy_mj"]) for r in runs])), 2)
        rows.append({
            "key": f"{key}_{dl_mode}",
            "mode": key,
            "downlink_mode": dl_mode,
            "label": label,
            "acc_mean": round(float(final_accs.mean()), 2),
            "acc_sd": round(float(final_accs.std(ddof=1)) if len(final_accs) > 1 else 0.0, 2),
            "ledger": avg_ledger,
            "fragments": avg_frags,
            "energy_mj": avg_energy,
            "runs": runs,
        })

    # Save CSV Summary with explicit conserved byte components
    with open("benchmark_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["Architecture", "Seeds", "Final Accuracy Mean (%)", "Final Accuracy SD (%)"]
            + ACCOUNTING_CSV_COLUMNS
            + ["Total 127B MTU Fragments", "Total Radio Energy (mJ)"]
        )
        for r in rows:
            writer.writerow(
                [r["label"], len(seeds), r["acc_mean"], r["acc_sd"]]
                + r["ledger"].as_kb_row()
                + [r["fragments"], r["energy_mj"]]
            )

    print("\n" + "=" * 138)
    print(
        f"{'Architecture':<56} | {'Acc mean±SD':>12} | {'Up KB':>8} | {'Down KB':>9} | "
        f"{'KEM KB':>6} | {'DSA KB':>6} | {'AEAD KB':>7} | {'Total KB':>9} | {'Energy mJ':>9}"
    )
    print("-" * 138)
    for r in rows:
        l = r["ledger"].as_kb_dict()
        print(
            f"{r['label']:<56} | {r['acc_mean']:>5.2f}±{r['acc_sd']:<5.2f} | "
            f"{l['uplink_kb']:>8.2f} | {l['downlink_kb']:>9.2f} | {l['kem_kb']:>6.2f} | "
            f"{l['dsa_kb']:>6.2f} | {l['aead_kb']:>7.2f} | {l['total_kb']:>9.2f} | {r['energy_mj']:>9.2f}"
        )
    print("=" * 138)

    # Generate 3-panel plot: Accuracy (mean ± SD), Stacked Byte Budget, Cumulative Energy
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    colors = {
        "classical_ecdh_float32": "#64748b",
        "naive_pqc_float32": "#dc2626",
        "aq_pqfl_float32": "#0d9488",
        "classical_ecdh_int8": "#94a3b8",
        "aq_pqfl_int8": "#1d4ed8",
    }
    short_legend = {
        "classical_ecdh_float32": "Classical (F32 DL)",
        "naive_pqc_float32": "Naive PQC (F32 DL)",
        "aq_pqfl_float32": "AQ-PQFL (F32 DL)",
        "classical_ecdh_int8": "Classical (INT8 DL)",
        "aq_pqfl_int8": "AQ-PQFL (INT8 DL)",
    }

    for r in rows:
        rounds_x = r["runs"][0]["round"]
        acc_mat = np.array([run["accuracy"] for run in r["runs"]], dtype=np.float64)
        mean_acc = acc_mat.mean(axis=0)
        sd_acc = acc_mat.std(axis=0, ddof=1) if len(r["runs"]) > 1 else np.zeros_like(mean_acc)
        ls = "--" if r["downlink_mode"] == "int8" else "-"
        axes[0].plot(rounds_x, mean_acc, marker="o", markersize=3.5, linestyle=ls, label=short_legend[r["key"]], color=colors[r["key"]])
        if len(r["runs"]) > 1:
            axes[0].fill_between(rounds_x, mean_acc - sd_acc, mean_acc + sd_acc, color=colors[r["key"]], alpha=0.10)

    axes[0].set_title(f"Global Accuracy (mean ± SD, n={len(seeds)} seeds)")
    axes[0].set_xlabel("Federated Round")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=7.5)

    # Panel 2: Stacked bidirectional wire byte budget breakdown (KB)
    x_pos = np.arange(len(rows))
    short_names = [
        "Classical\n(F32 DL)",
        "Naive PQC\n(F32 DL)",
        "AQ-PQFL\n(F32 DL)",
        "Classical\n(INT8 DL*)",
        "AQ-PQFL\n(INT8 DL*)",
    ]
    comp_specs = [
        ("downlink_kb", "Downlink Model/Δ", "#94a3b8"),
        ("uplink_kb", "Uplink Payload", "#0d9488"),
        ("dsa_kb", "ML-DSA-65 Sig", "#f59e0b"),
        ("kem_kb", "ML-KEM-768 HS", "#dc2626"),
        ("aead_kb", "AEAD+Header", "#1d4ed8"),
    ]
    bottom = np.zeros(len(rows))
    for field, lbl, col in comp_specs:
        vals = np.array([r["ledger"].as_kb_dict()[field] for r in rows])
        axes[1].bar(x_pos, vals, bottom=bottom, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        bottom += vals
    for i, total in enumerate(bottom):
        axes[1].text(i, total + bottom.max() * 0.02, f"{total:,.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(short_names, fontsize=8)
    axes[1].set_ylabel("Total Bidirectional Wire Data (KB)")
    axes[1].set_title("Exact Byte Budget (incl. INT8 Downlink Ablation*)")
    axes[1].set_ylim(0, bottom.max() * 1.2)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=7.2)

    # Panel 3: Cumulative radio energy (mean across seeds)
    for r in rows:
        rounds_x = r["runs"][0]["round"]
        e_mat = np.array([np.cumsum(run["energy_mj"]) for run in r["runs"]], dtype=np.float64)
        ls = "--" if r["downlink_mode"] == "int8" else "-"
        axes[2].plot(rounds_x, e_mat.mean(axis=0), marker="^", markersize=3.5, linestyle=ls, label=short_legend[r["key"]], color=colors[r["key"]])
    axes[2].set_title("Cumulative Radio Energy (mJ, bidirectional)")
    axes[2].set_xlabel("Federated Round")
    axes[2].set_ylabel("Energy Consumed (mJ)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper left", fontsize=7.5)

    fig.suptitle(
        f"AQ-PQFL Byte-Budget Study w/ INT8 Downlink Ablation — {args.dataset.upper()} "
        f"(α={args.alpha}, {args.clients} clients, {args.rounds} rounds, {len(seeds)} seeds)\n"
        "*INT8 DL broadcasts quantized delta after round 1; late-joining/dropped clients fall back to a full snapshot",
        fontsize=11,
        y=1.05,
    )
    plt.tight_layout()
    plt.savefig("benchmark_results.png", dpi=200, bbox_inches="tight")
    print("Saved benchmark_results.png and benchmark_summary.csv")


if __name__ == "__main__":
    main()
