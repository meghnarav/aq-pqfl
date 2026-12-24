"""
Issue #4: Hardened Flower (`flwr`) Simulation Integration for AQ-PQFL.

Security hardening (P0 fixes):
  - Trusted server-side `ML-DSA-65` public-key registry (pre-provisioned by the
    orchestrator; server never reads public keys from client-written files).
  - Client `cid` is derived strictly from the verified signature's registry entry;
    client-reported `cid` and `num_examples` are never trusted.
  - HKDF-SHA256 key derivation from `ML-KEM-768` shared secrets, explicit
    `PacketHeader` bound as AEAD AAD, `ML-DSA-65` signatures over
    `header || nonce || ciphertext`, and server-side replay protection.
  - Uniform aggregation weights (immune to inflated `num_examples = 10**9`).
  - Zero valid updates in a round are handled safely without crashing.
  - No plaintext session keys or signing keys are written to disk.

Outputs: flower_summary.csv
"""

import argparse
import base64
import csv
import hashlib
import os
from collections import OrderedDict
from typing import Dict, List, Tuple, Union

import numpy as np
import oqs
import torch
from flwr.client import ClientApp, NumPyClient
from flwr.common import (
    Context,
    FitIns,
    FitRes,
    Scalar,
    ndarrays_to_parameters,
)
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg
from flwr.simulation import run_simulation

from compression import compress_gradients, decompress_gradients, profile_iot_radio
from model_and_data import load_federated_dataset
from pqc_crypto import (
    PROTOCOL_VERSION,
    PacketHeader,
    ReplayProtectionCache,
    derive_session_key,
    split_packet,
)
from run_benchmark import evaluate_global, train_local_client


KEM_ALG = "ML-KEM-768"
SIG_ALG = "ML-DSA-65"
ROTATION_INTERVAL = 5

# Process-local in-memory session cache (never written to disk).
_WORKER_SESSIONS: dict[tuple[int, int], tuple[int, bytes, bytes]] = {}


def get_parameters(model: torch.nn.Module) -> List[np.ndarray]:
    return [val.detach().cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: torch.nn.Module, parameters: List[np.ndarray]) -> None:
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


def compute_model_hash(parameters: List[np.ndarray]) -> bytes:
    """Computes SHA-256 over the current global model weight arrays."""
    h = hashlib.sha256()
    for arr in parameters:
        h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    return h.digest()


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def provision_client_identities(num_clients: int) -> tuple[dict[str, bytes], dict[int, bytes]]:
    """
    Trusted server-side enrollment: returns
      - `trusted_registry`: {client_id_str: mldsa_public_key_bytes} (server retains)
      - `client_secret_keys`: {cid_int: mldsa_secret_key_bytes} (provisioned to each client)
    """
    trusted_registry: dict[str, bytes] = {}
    client_secret_keys: dict[int, bytes] = {}
    for cid in range(num_clients):
        signer = oqs.Signature(SIG_ALG)
        pk = signer.generate_keypair()
        sk = signer.export_secret_key()
        trusted_registry[f"client-{cid}"] = pk
        client_secret_keys[cid] = sk
    return trusted_registry, client_secret_keys


def verify_and_aggregate_round(
    server_round: int,
    expected_model_hash: bytes,
    submissions: list[dict],
    *,
    trusted_registry: dict[str, bytes],
    kem_servers: dict[str, object],
    session_keys: dict[str, tuple[int, bytes, bytes]],
    replay_cache: ReplayProtectionCache,
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
) -> tuple[list[dict], list[float], dict]:
    """
    Pure server-side verification and aggregation helper.

    - Resolves `client_id` strictly from the verified ML-DSA-65 public key in
      `trusted_registry` (ignores any client-supplied `cid` metadata).
    - Ignores client-supplied `num_examples` and uses uniform weights across
      all verified updates.
    - Enforces `header.round == server_round`, `header.model_hash == expected_model_hash`,
      AEAD AAD binding, and replay protection.
    - Handles zero valid updates safely.
    """
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    verified_deltas: list[dict] = []
    verified_cids: list[str] = []
    rejected = 0
    handshakes = 0
    wire_bytes = 0
    fragments = 0
    energy_mj = 0.0

    for sub in submissions:
        try:
            encrypted_blob = _b64d(str(sub["packet_b64"]))
            signature = _b64d(str(sub["sig_b64"]))
            kem_ct_b64 = str(sub.get("kem_ct_b64", ""))
            proxy_cid = str(sub["proxy_cid"])

            header, header_bytes, nonce, ciphertext = split_packet(encrypted_blob)
        except Exception:
            rejected += 1
            continue

        # 1. Authenticate `header || nonce || ciphertext` strictly against the trusted registry.
        # Derive `verified_cid` solely from the registry entry whose public key verifies.
        candidate_pk = trusted_registry.get(header.client_id)
        if candidate_pk is None:
            rejected += 1
            continue

        verifier = oqs.Signature(SIG_ALG)
        try:
            sig_ok = bool(verifier.verify(header_bytes + nonce + ciphertext, signature, candidate_pk))
        except Exception:
            sig_ok = False
        if not sig_ok:
            rejected += 1
            continue

        verified_cid = header.client_id

        # 2. Enforce expected round and model hash bindings.
        if header.round != server_round or header.model_hash != expected_model_hash:
            rejected += 1
            continue

        # 3. Check replay cache before decrypting.
        if replay_cache.has_seen(header, nonce):
            rejected += 1
            continue

        # 4. Recover session key via ML-KEM-768 decapsulation + HKDF-SHA256 on rekey.
        if kem_ct_b64:
            try:
                kem_ct = _b64d(kem_ct_b64)
                kem_ct_hash = hashlib.sha256(kem_ct).digest()
                if kem_ct_hash != header.kem_ciphertext_hash:
                    rejected += 1
                    continue
                server_kem = kem_servers.get(proxy_cid)
                if server_kem is None:
                    rejected += 1
                    continue
                shared_secret = server_kem.decap_secret(kem_ct)
                session_key = derive_session_key(
                    shared_secret,
                    kem_alg=KEM_ALG,
                    protocol_version=PROTOCOL_VERSION,
                    key_epoch=header.key_epoch,
                )
            except Exception:
                rejected += 1
                continue
            did_rekey = True
        else:
            cached = session_keys.get(verified_cid)
            if cached is None:
                rejected += 1
                continue
            cached_epoch, session_key, cached_ct_hash = cached
            if header.key_epoch != cached_epoch or header.kem_ciphertext_hash != cached_ct_hash:
                rejected += 1
                continue
            did_rekey = False

        # 5. Decrypt with `header_bytes` as AEAD AAD and strictly decompress (no pickle).
        try:
            compressed = AESGCM(session_key).decrypt(nonce, ciphertext, header_bytes)
            delta = decompress_gradients(compressed, expected_shapes=expected_shapes)
        except Exception:
            rejected += 1
            continue

        # Commit session key and replay marker only after full verification succeeds.
        if did_rekey:
            session_keys[verified_cid] = (header.key_epoch, session_key, header.kem_ciphertext_hash)
            handshakes += 1
        replay_cache.record(header, nonce)

        verified_deltas.append(delta)
        verified_cids.append(verified_cid)
        radio = profile_iot_radio(len(encrypted_blob) + len(signature) + (len(_b64d(kem_ct_b64)) + 1184 if kem_ct_b64 else 0), mtu_bytes=127)
        wire_bytes += len(encrypted_blob) + len(signature)
        fragments += int(radio["mtu_fragments"])
        energy_mj += float(radio["radio_energy_mj"])

    # Uniform weights: client-supplied `num_examples` is never trusted.
    if verified_deltas:
        uniform_w = 1.0 / len(verified_deltas)
        weights = [uniform_w] * len(verified_deltas)
    else:
        weights = []

    stats = {
        "verified": len(verified_deltas),
        "rejected": rejected,
        "total": len(submissions),
        "verified_cids": verified_cids,
        "handshakes": handshakes,
        "wire_bytes": wire_bytes,
        "mtu_fragments": fragments,
        "energy_mj": round(energy_mj, 2),
    }
    return verified_deltas, weights, stats


def _build_client_app(
    dataset: str,
    alpha: float,
    num_clients: int,
    top_k_ratio: float,
    client_secret_keys: dict[int, bytes],
    run_id: int,
    seed: int,
) -> ClientApp:
    def client_fn(context: Context):
        cid = int(context.node_config["partition-id"])
        client_id_str = f"client-{cid}"
        data = load_federated_dataset(
            dataset=dataset, num_clients=num_clients, alpha=alpha, seed=seed
        )
        model = data["model_fn"]()
        loader = data["client_loaders"][cid]
        test_loader = data["test_loader"]
        sk_bytes = client_secret_keys[cid]

        class AQPQFLClient(NumPyClient):
            def get_parameters(self, config):
                return get_parameters(model)

            def fit(self, parameters, config):
                from cryptography.hazmat.primitives.ciphers.aead import AESGCM

                server_round = int(config["server_round"])
                key_epoch = int(config["key_epoch"])
                model_hash = _b64d(str(config["model_hash_b64"]))

                set_parameters(model, parameters)
                delta = train_local_client(
                    model, loader, epochs=data["local_epochs"], lr=data["lr"]
                )
                compressed = compress_gradients(
                    delta, top_k_ratio=top_k_ratio, quantize_int8=True
                )

                # Rotate ML-KEM-768 session key in memory only (never written to disk).
                cache_key = (run_id, cid)
                cached = _WORKER_SESSIONS.get(cache_key)
                need_rekey = (
                    bool(config.get("rekey", False))
                    or cached is None
                    or cached[0] != key_epoch
                )

                kem_ct_b64 = ""
                if need_rekey:
                    server_pk = _b64d(str(config["server_kem_pk"]))
                    client_kem = oqs.KeyEncapsulation(KEM_ALG)
                    kem_ct, shared_secret = client_kem.encap_secret(server_pk)
                    kem_ct_hash = hashlib.sha256(kem_ct).digest()
                    session_key = derive_session_key(
                        shared_secret,
                        kem_alg=KEM_ALG,
                        protocol_version=PROTOCOL_VERSION,
                        key_epoch=key_epoch,
                    )
                    _WORKER_SESSIONS[cache_key] = (key_epoch, session_key, kem_ct_hash)
                    kem_ct_b64 = _b64e(kem_ct)
                else:
                    _, session_key, kem_ct_hash = cached

                header = PacketHeader(
                    version=PROTOCOL_VERSION,
                    client_id=client_id_str,
                    round=server_round,
                    model_hash=model_hash,
                    key_epoch=key_epoch,
                    kem_ciphertext_hash=kem_ct_hash,
                )
                header_bytes = header.to_bytes()
                nonce = os.urandom(12)
                ciphertext = AESGCM(session_key).encrypt(nonce, compressed, header_bytes)
                signed_blob = header_bytes + nonce + ciphertext

                signer = oqs.Signature(SIG_ALG, secret_key=sk_bytes)
                signature = signer.sign(signed_blob)

                metrics: Dict[str, Scalar] = {
                    "packet_b64": _b64e(signed_blob),
                    "sig_b64": _b64e(signature),
                    "kem_ct_b64": kem_ct_b64,
                }
                # Return placeholder parameters; server aggregates verified signed deltas directly.
                return parameters, len(loader.dataset), metrics

            def evaluate(self, parameters, config):
                set_parameters(model, parameters)
                acc = evaluate_global(model, test_loader)
                return float(100.0 - acc), len(test_loader.dataset), {"accuracy": float(acc)}

        return AQPQFLClient().to_client()

    return ClientApp(client_fn=client_fn)


def run_flower(
    dataset: str = "mnist",
    alpha: float = 0.5,
    num_clients: int = 6,
    num_rounds: int = 8,
    top_k_ratio: float = 0.20,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    init_data = load_federated_dataset(
        dataset=dataset, num_clients=num_clients, alpha=alpha, seed=seed
    )
    eval_model = init_data["model_fn"]()
    init_params = ndarrays_to_parameters(get_parameters(eval_model))
    test_loader = init_data["test_loader"]
    param_keys = list(eval_model.state_dict().keys())
    expected_shapes = {k: tuple(v.shape) for k, v in eval_model.state_dict().items()}

    # Trusted orchestrator provisions identities in memory (no keys on disk).
    trusted_registry, client_secret_keys = provision_client_identities(num_clients)
    run_id = int.from_bytes(os.urandom(4), "big")
    replay_cache = ReplayProtectionCache()
    round_logs: list[dict] = []

    server_state = {
        "weights": get_parameters(eval_model),
        "key_epoch": 0,
        "kem_servers": {},      # proxy.cid -> oqs.KeyEncapsulation
        "kem_pks": {},          # proxy.cid -> server_kem_pk_b64 (public key only)
        "session_keys": {},     # verified_cid -> (key_epoch, session_key, kem_ct_hash)
    }

    class AQPQFLFedAvg(FedAvg):
        def configure_fit(self, server_round, parameters, client_manager):
            rekey = (server_round == 1) or ((server_round - 1) % ROTATION_INTERVAL == 0)
            if rekey:
                server_state["key_epoch"] += 1
            model_hash_b64 = _b64e(compute_model_hash(server_state["weights"]))

            instructions = super().configure_fit(server_round, parameters, client_manager)
            updated = []
            for proxy, fit_ins in instructions:
                cfg = dict(fit_ins.config)
                cfg["server_round"] = server_round
                cfg["key_epoch"] = server_state["key_epoch"]
                cfg["model_hash_b64"] = model_hash_b64
                cfg["rekey"] = rekey
                if rekey or proxy.cid not in server_state["kem_servers"]:
                    server_kem = oqs.KeyEncapsulation(KEM_ALG)
                    server_pk = server_kem.generate_keypair()
                    server_state["kem_servers"][proxy.cid] = server_kem
                    server_state["kem_pks"][proxy.cid] = _b64e(server_pk)
                cfg["server_kem_pk"] = server_state["kem_pks"][proxy.cid]
                updated.append((proxy, FitIns(fit_ins.parameters, cfg)))
            return updated

        def aggregate_fit(
            self,
            server_round: int,
            results: List[Tuple[ClientProxy, FitRes]],
            failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
        ):
            if failures:
                raise RuntimeError(f"Flower client failures in round {server_round}: {failures}")

            submissions = [
                {
                    "proxy_cid": proxy.cid,
                    "packet_b64": fit_res.metrics["packet_b64"],
                    "sig_b64": fit_res.metrics["sig_b64"],
                    "kem_ct_b64": fit_res.metrics.get("kem_ct_b64", ""),
                }
                for proxy, fit_res in results
            ]

            expected_model_hash = compute_model_hash(server_state["weights"])
            verified_deltas, weights, stats = verify_and_aggregate_round(
                server_round=server_round,
                expected_model_hash=expected_model_hash,
                submissions=submissions,
                trusted_registry=trusted_registry,
                kem_servers=server_state["kem_servers"],
                session_keys=server_state["session_keys"],
                replay_cache=replay_cache,
                expected_shapes=expected_shapes,
            )

            # Safe no-op if zero valid updates survived authentication.
            if verified_deltas:
                set_parameters(eval_model, server_state["weights"])
                new_state = eval_model.state_dict()
                for k in param_keys:
                    avg_delta = sum(float(weights[i]) * verified_deltas[i][k] for i in range(len(verified_deltas)))
                    new_state[k] = new_state[k] + avg_delta
                eval_model.load_state_dict(new_state)
                server_state["weights"] = get_parameters(eval_model)
            else:
                set_parameters(eval_model, server_state["weights"])

            acc = evaluate_global(eval_model, test_loader)
            round_logs.append({
                "round": server_round,
                "accuracy": round(acc, 2),
                "verified": stats["verified"],
                "total_clients": stats["total"],
                "handshakes": stats["handshakes"],
                "wire_kb": round(stats["wire_bytes"] / 1024.0, 2),
                "mtu_fragments": stats["mtu_fragments"],
                "energy_mj": stats["energy_mj"],
            })
            return ndarrays_to_parameters(server_state["weights"]), {
                "accuracy": acc,
                "sigs_verified": stats["verified"],
            }

    def server_fn(context: Context):
        strategy = AQPQFLFedAvg(
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=num_clients,
            min_available_clients=num_clients,
            initial_parameters=init_params,
        )
        return ServerAppComponents(
            strategy=strategy,
            config=ServerConfig(num_rounds=num_rounds),
        )

    client_app = _build_client_app(
        dataset=dataset,
        alpha=alpha,
        num_clients=num_clients,
        top_k_ratio=top_k_ratio,
        client_secret_keys=client_secret_keys,
        run_id=run_id,
        seed=seed,
    )
    server_app = ServerApp(server_fn=server_fn)

    print(
        f"Starting hardened Flower (flwr) simulation: {dataset.upper()} (α={alpha}), "
        f"{num_clients} clients, {num_rounds} rounds, ML-KEM-768 (K={ROTATION_INTERVAL}) + ML-DSA-65..."
    )
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=num_clients,
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )

    with open("flower_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Round",
            "Accuracy (%)",
            "ML-DSA-65 Verified",
            "Total Clients",
            "ML-KEM-768 Handshakes",
            "Wire Data (KB)",
            "127B MTU Fragments",
            "Radio Energy (mJ)",
        ])
        for r in round_logs:
            writer.writerow([
                r["round"],
                r["accuracy"],
                r["verified"],
                r["total_clients"],
                r["handshakes"],
                r["wire_kb"],
                r["mtu_fragments"],
                r["energy_mj"],
            ])

    print("\n" + "=" * 96)
    print(
        f"{'Round':>5} | {'Acc (%)':>7} | {'ML-DSA Verified':>15} | {'HS':>3} | "
        f"{'Wire (KB)':>10} | {'Fragments':>9} | {'Energy (mJ)':>11}"
    )
    print("-" * 96)
    for r in round_logs:
        print(
            f"{r['round']:>5d} | {r['accuracy']:>7.2f} | {r['verified']:>6d}/{r['total_clients']:<8d} | "
            f"{r['handshakes']:>3d} | {r['wire_kb']:>10.2f} | {r['mtu_fragments']:>9d} | {r['energy_mj']:>11.2f}"
        )
    print("=" * 96)
    total_ver = sum(r["verified"] for r in round_logs)
    total_cli = sum(r["total_clients"] for r in round_logs)
    print(
        f"Flower simulation complete: final accuracy={round_logs[-1]['accuracy']:.2f}%, "
        f"ML-DSA-65 signatures verified={total_ver}/{total_cli}"
    )
    print("Saved flower_summary.csv")


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL Flower Simulation (Hardened)")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "synthetic"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--clients", type=int, default=6)
    parser.add_argument("--top-k", type=float, default=0.20)
    return parser.parse_args()


def main():
    args = parse_args()
    run_flower(
        dataset=args.dataset,
        alpha=args.alpha,
        num_clients=args.clients,
        num_rounds=args.rounds,
        top_k_ratio=args.top_k,
    )


if __name__ == "__main__":
    main()
