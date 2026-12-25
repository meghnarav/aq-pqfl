"""
Issue #4: Hardened Flower (`flwr`) Simulation Integration for AQ-PQFL.

Security & accounting hardening:
  - Uses Flower's `context.state` (`ConfigRecord`) for per-client session caching
    across rounds (no global `_WORKER_SESSIONS` dict, no plaintext keys on disk).
  - Pre-provisioned trusted server-side `ML-DSA-65` client public-key registry;
    client `cid` derived strictly from verified signature registry entry.
  - Mutual authentication: server signs BOTH its `ML-KEM-768` public key and
    every broadcast global model hash with the server's `ML-DSA-65` identity key;
    clients verify both before encapsulating or loading weights.
  - Strictly ONE accepted update per `client_id` per `round` (duplicate IDs
    rejected even with distinct nonces).
  - Per-update L2 norm clipping (computed in float64 to prevent float32 overflow
    on extreme `1e30` inputs) prior to uniform-weight FedAvg aggregation.
  - Uses shared `ByteLedger` for exact bidirectional wire accounting.

Outputs: flower_summary.csv
"""

import argparse
import base64
import csv
import hashlib
import math
import os
from collections import OrderedDict
from typing import Dict, List, Tuple, Union

import numpy as np
import oqs
import torch
from flwr.client import ClientApp, NumPyClient
from flwr.common import (
    ConfigRecord,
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

from accounting import ACCOUNTING_CSV_COLUMNS, ByteLedger
from compression import compress_gradients, decompress_gradients, profile_iot_radio
from model_and_data import load_federated_dataset
from pqc_crypto import (
    MLDSASigner,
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
DEFAULT_MAX_UPDATE_NORM = 5.0
SESSION_RECORD_KEY = "aqpqfl_session"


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


def clip_update_l2(
    delta: dict[str, torch.Tensor], max_norm: float = DEFAULT_MAX_UPDATE_NORM
) -> tuple[dict[str, torch.Tensor], bool, float]:
    """
    Clips a client update delta to global L2 norm <= `max_norm`.
    Computes the norm in float64 so extreme values (e.g. `1e30`) never overflow
    float32 squaring into `inf`.
    """
    if max_norm <= 0:
        raise ValueError(f"max_norm must be > 0, got {max_norm}")

    sq_sum = 0.0
    for tensor in delta.values():
        arr64 = tensor.detach().cpu().to(torch.float64)
        if not torch.all(torch.isfinite(arr64)):
            raise ValueError("Update contains non-finite values")
        sq_sum += float((arr64 * arr64).sum().item())

    norm = math.sqrt(sq_sum)
    if norm > max_norm:
        scale = max_norm / norm
        clipped = {k: (v.detach().to(torch.float64) * scale).to(torch.float32) for k, v in delta.items()}
        return clipped, True, norm
    return delta, False, norm


def provision_client_identities(num_clients: int) -> tuple[dict[str, bytes], dict[int, bytes]]:
    """Trusted server-side enrollment returning (trusted_pk_registry, client_sks)."""
    trusted_registry: dict[str, bytes] = {}
    client_secret_keys: dict[int, bytes] = {}
    for cid in range(num_clients):
        signer = oqs.Signature(SIG_ALG)
        pk = signer.generate_keypair()
        sk = signer.export_secret_key()
        trusted_registry[f"client-{cid}"] = pk
        client_secret_keys[cid] = sk
    return trusted_registry, client_secret_keys


def verify_server_broadcast(
    *,
    server_round: int,
    key_epoch: int,
    target_id: str,
    parameters: List[np.ndarray],
    claimed_model_hash: bytes,
    model_sig: bytes,
    server_kem_pk: bytes | None,
    kem_pk_sig: bytes | None,
    server_public_key: bytes,
) -> None:
    """
    Client-side verification of server-authenticated broadcast model and
    (when provided) server `ML-KEM-768` public key. Raises ValueError on any failure.
    """
    actual_hash = compute_model_hash(parameters)
    if actual_hash != claimed_model_hash:
        raise ValueError("Broadcast global model hash mismatch")

    mdl_ok, _ = MLDSASigner.verify_server_model(
        server_round, key_epoch, actual_hash, model_sig, server_public_key, sig_alg=SIG_ALG
    )
    if not mdl_ok:
        raise ValueError("Invalid server ML-DSA-65 signature on global model")

    if server_kem_pk is not None:
        if kem_pk_sig is None:
            raise ValueError("Missing server signature on ML-KEM-768 public key")
        kem_ok, _ = MLDSASigner.verify_server_kem_pk(
            server_round, key_epoch, target_id, server_kem_pk, kem_pk_sig, server_public_key, sig_alg=SIG_ALG
        )
        if not kem_ok:
            raise ValueError("Invalid server ML-DSA-65 signature on ML-KEM-768 public key")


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
    max_update_norm: float = DEFAULT_MAX_UPDATE_NORM,
    downlink_model_bytes_per_client: int = 0,
    server_sig_bytes_total: int = 0,
) -> tuple[list[dict], list[float], dict]:
    """
    Pure server-side verification, deduplication, L2 clipping, and aggregation.

    Enforces:
      - `client_id` derived strictly from verified ML-DSA-65 registry entry.
      - At most ONE accepted update per `client_id` per `round` (even with fresh nonces).
      - `header.round == server_round`, `header.model_hash == expected_model_hash`.
      - Replay protection cache & AEAD AAD header verification.
      - Global L2 norm clipping (`max_update_norm`) prior to uniform FedAvg.
      - Exact wire conservation via `ByteLedger`.
    """
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    verified_deltas: list[dict] = []
    verified_cids: list[str] = []
    seen_cids_this_round: set[str] = set()
    rejected = 0
    duplicates_rejected = 0
    clipped_count = 0
    handshakes = 0
    ledger = ByteLedger()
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

        # 1. Authenticate `header || nonce || ciphertext` against trusted registry.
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

        # 2. Strictly one update per client_id per round (rejects duplicate nonces or fresh nonces).
        if verified_cid in seen_cids_this_round:
            rejected += 1
            duplicates_rejected += 1
            continue

        # 3. Enforce round and model hash bindings.
        if header.round != server_round or header.model_hash != expected_model_hash:
            rejected += 1
            continue

        # 4. Reject exact packet replays.
        if replay_cache.has_seen(header, nonce):
            rejected += 1
            continue

        # 5. Recover session key via ML-KEM-768 decapsulation + HKDF-SHA256 on rekey.
        kem_hs_bytes = 0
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
                kem_hs_bytes = len(kem_ct) + 1184  # ML-KEM-768 ciphertext + public key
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

        # 6. Decrypt with header as AAD, decompress strictly (no pickle), and L2-clip.
        try:
            compressed = AESGCM(session_key).decrypt(nonce, ciphertext, header_bytes)
            delta = decompress_gradients(compressed, expected_shapes=expected_shapes)
            delta, was_clipped, _orig_norm = clip_update_l2(delta, max_norm=max_update_norm)
        except Exception:
            rejected += 1
            continue

        if did_rekey:
            session_keys[verified_cid] = (header.key_epoch, session_key, header.kem_ciphertext_hash)
            handshakes += 1
        if was_clipped:
            clipped_count += 1
        seen_cids_this_round.add(verified_cid)
        replay_cache.record(header, nonce)

        # Framing bytes = header + 12B nonce + 16B GCM tag
        aead_framing_bytes = len(header_bytes) + len(nonce) + 16
        entry = ledger.add(
            uplink_payload_bytes=len(compressed),
            downlink_model_bytes=downlink_model_bytes_per_client,
            kem_handshake_bytes=kem_hs_bytes,
            dsa_signature_bytes=len(signature),
            aead_framing_bytes=aead_framing_bytes,
        )
        radio = profile_iot_radio(entry["total_wire_bytes"], mtu_bytes=127)
        fragments += int(radio["mtu_fragments"])
        energy_mj += float(radio["radio_energy_mj"])

        verified_deltas.append(delta)
        verified_cids.append(verified_cid)

    if server_sig_bytes_total > 0:
        srv_entry = ledger.add(dsa_signature_bytes=server_sig_bytes_total)
        srv_radio = profile_iot_radio(srv_entry["total_wire_bytes"], mtu_bytes=127)
        fragments += int(srv_radio["mtu_fragments"])
        energy_mj += float(srv_radio["radio_energy_mj"])

    if verified_deltas:
        uniform_w = 1.0 / len(verified_deltas)
        weights = [uniform_w] * len(verified_deltas)
    else:
        weights = []

    stats = {
        "verified": len(verified_deltas),
        "rejected": rejected,
        "duplicates_rejected": duplicates_rejected,
        "clipped": clipped_count,
        "total": len(submissions),
        "verified_cids": verified_cids,
        "handshakes": handshakes,
        "ledger": ledger,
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
    server_public_key: bytes,
    seed: int,
) -> ClientApp:
    def client_fn(context: Context):
        cid = int(context.node_config["partition-id"])
        client_id_str = f"client-{cid}"
        client_state = context.state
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
                target_id = str(config["target_id"])
                model_hash = _b64d(str(config["model_hash_b64"]))
                model_sig = _b64d(str(config["model_sig_b64"]))
                rekey = bool(config.get("rekey", False))

                server_kem_pk = None
                kem_pk_sig = None
                if "server_kem_pk" in config and config["server_kem_pk"]:
                    server_kem_pk = _b64d(str(config["server_kem_pk"]))
                    kem_pk_sig = _b64d(str(config["server_kem_pk_sig"]))

                # Verify server identity on global model and (if sent) ML-KEM public key
                # BEFORE encapsulating or loading weights.
                verify_server_broadcast(
                    server_round=server_round,
                    key_epoch=key_epoch,
                    target_id=target_id,
                    parameters=parameters,
                    claimed_model_hash=model_hash,
                    model_sig=model_sig,
                    server_kem_pk=server_kem_pk,
                    kem_pk_sig=kem_pk_sig,
                    server_public_key=server_public_key,
                )

                set_parameters(model, parameters)
                delta = train_local_client(
                    model, loader, epochs=data["local_epochs"], lr=data["lr"]
                )
                compressed = compress_gradients(
                    delta, top_k_ratio=top_k_ratio, quantize_int8=True
                )

                # Retrieve persistent per-client session state from Flower `context.state`.
                rec = client_state.config_records.get(SESSION_RECORD_KEY)
                has_valid_cache = (
                    rec is not None
                    and int(rec["key_epoch"]) == key_epoch
                )

                kem_ct_b64 = ""
                if rekey or not has_valid_cache:
                    if server_kem_pk is None:
                        raise ValueError("Rekey requested but no authenticated server_kem_pk received")
                    client_kem = oqs.KeyEncapsulation(KEM_ALG)
                    kem_ct, shared_secret = client_kem.encap_secret(server_kem_pk)
                    kem_ct_hash = hashlib.sha256(kem_ct).digest()
                    session_key = derive_session_key(
                        shared_secret,
                        kem_alg=KEM_ALG,
                        protocol_version=PROTOCOL_VERSION,
                        key_epoch=key_epoch,
                    )
                    client_state.config_records[SESSION_RECORD_KEY] = ConfigRecord({
                        "key_epoch": int(key_epoch),
                        "session_key_b64": _b64e(session_key),
                        "kem_ct_hash_b64": _b64e(kem_ct_hash),
                    })
                    kem_ct_b64 = _b64e(kem_ct)
                else:
                    assert rec is not None
                    session_key = _b64d(str(rec["session_key_b64"]))
                    kem_ct_hash = _b64d(str(rec["kem_ct_hash_b64"]))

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
    max_update_norm: float = DEFAULT_MAX_UPDATE_NORM,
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

    # Trusted orchestrator provisions client and server ML-DSA-65 identities in memory.
    trusted_registry, client_secret_keys = provision_client_identities(num_clients)
    server_signer = MLDSASigner(SIG_ALG)
    replay_cache = ReplayProtectionCache()
    round_logs: list[dict] = []
    total_ledger = ByteLedger()

    server_state = {
        "weights": get_parameters(eval_model),
        "key_epoch": 0,
        "kem_servers": {},
        "kem_pks": {},
        "kem_pk_sigs": {},
        "session_keys": {},
        "last_dl_bytes_per_client": 0,
        "last_server_sig_bytes": 0,
    }

    class AQPQFLFedAvg(FedAvg):
        def configure_fit(self, server_round, parameters, client_manager):
            rekey = (server_round == 1) or ((server_round - 1) % ROTATION_INTERVAL == 0)
            if rekey:
                server_state["key_epoch"] += 1
            key_epoch = server_state["key_epoch"]

            model_hash = compute_model_hash(server_state["weights"])
            model_hash_b64 = _b64e(model_hash)
            model_sig, _ = server_signer.sign_server_model(server_round, key_epoch, model_hash)
            model_sig_b64 = _b64e(model_sig)

            set_parameters(eval_model, server_state["weights"])
            server_state["last_dl_bytes_per_client"] = len(
                compress_gradients(eval_model.state_dict(), top_k_ratio=1.0, quantize_int8=False)
            )
            server_sig_total = 0

            instructions = super().configure_fit(server_round, parameters, client_manager)
            updated = []
            for proxy, fit_ins in instructions:
                cfg = dict(fit_ins.config)
                cfg["server_round"] = server_round
                cfg["key_epoch"] = key_epoch
                cfg["target_id"] = proxy.cid
                cfg["model_hash_b64"] = model_hash_b64
                cfg["model_sig_b64"] = model_sig_b64
                cfg["rekey"] = rekey
                server_sig_total += len(model_sig)

                if rekey or proxy.cid not in server_state["kem_servers"]:
                    server_kem = oqs.KeyEncapsulation(KEM_ALG)
                    server_pk = server_kem.generate_keypair()
                    kem_pk_sig, _ = server_signer.sign_server_kem_pk(
                        server_round, key_epoch, proxy.cid, server_pk
                    )
                    server_state["kem_servers"][proxy.cid] = server_kem
                    server_state["kem_pks"][proxy.cid] = _b64e(server_pk)
                    server_state["kem_pk_sigs"][proxy.cid] = _b64e(kem_pk_sig)
                    cfg["server_kem_pk"] = server_state["kem_pks"][proxy.cid]
                    cfg["server_kem_pk_sig"] = server_state["kem_pk_sigs"][proxy.cid]
                    server_sig_total += len(kem_pk_sig)
                updated.append((proxy, FitIns(fit_ins.parameters, cfg)))

            server_state["last_server_sig_bytes"] = server_sig_total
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
                max_update_norm=max_update_norm,
                downlink_model_bytes_per_client=server_state["last_dl_bytes_per_client"],
                server_sig_bytes_total=server_state["last_server_sig_bytes"],
            )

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

            total_ledger.add_entry(stats["ledger"].as_bytes_dict())
            acc = evaluate_global(eval_model, test_loader)
            round_logs.append({
                "round": server_round,
                "accuracy": round(acc, 2),
                "verified": stats["verified"],
                "total_clients": stats["total"],
                "clipped": stats["clipped"],
                "handshakes": stats["handshakes"],
                "ledger": stats["ledger"],
                "mtu_fragments": stats["mtu_fragments"],
                "energy_mj": stats["energy_mj"],
            })
            return ndarrays_to_parameters(server_state["weights"]), {
                "accuracy": acc,
                "sigs_verified": stats["verified"],
                "handshakes": stats["handshakes"],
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
        server_public_key=server_signer.public_key,
        seed=seed,
    )
    server_app = ServerApp(server_fn=server_fn)

    print(
        f"Starting hardened Flower (flwr) simulation: {dataset.upper()} (α={alpha}), "
        f"{num_clients} clients, {num_rounds} rounds, ML-KEM-768 (K={ROTATION_INTERVAL}), "
        f"mutual ML-DSA-65, L2 clip={max_update_norm}..."
    )
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=num_clients,
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )

    with open("flower_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["Round", "Accuracy (%)", "ML-DSA-65 Verified", "Total Clients", "ML-KEM-768 Handshakes", "Clipped Updates"]
            + ACCOUNTING_CSV_COLUMNS
            + ["127B MTU Fragments", "Radio Energy (mJ)"]
        )
        for r in round_logs:
            writer.writerow(
                [r["round"], r["accuracy"], r["verified"], r["total_clients"], r["handshakes"], r["clipped"]]
                + r["ledger"].as_kb_row()
                + [r["mtu_fragments"], r["energy_mj"]]
            )

    print("\n" + "=" * 136)
    print(
        f"{'Rnd':>3} | {'Acc %':>6} | {'Verified':>8} | {'HS':>2} | {'Clip':>4} | "
        f"{'Up KB':>7} | {'Down KB':>8} | {'KEM KB':>6} | {'DSA KB':>6} | {'AEAD KB':>7} | {'Total KB':>8} | {'Energy mJ':>9}"
    )
    print("-" * 136)
    for r in round_logs:
        l = r["ledger"].as_kb_dict()
        print(
            f"{r['round']:>3d} | {r['accuracy']:>6.2f} | {r['verified']:>3d}/{r['total_clients']:<4d} | "
            f"{r['handshakes']:>2d} | {r['clipped']:>4d} | {l['uplink_kb']:>7.2f} | {l['downlink_kb']:>8.2f} | "
            f"{l['kem_kb']:>6.2f} | {l['dsa_kb']:>6.2f} | {l['aead_kb']:>7.2f} | {l['total_kb']:>8.2f} | {r['energy_mj']:>9.2f}"
        )
    print("=" * 136)
    hs_seq = [r["handshakes"] for r in round_logs]
    tl = total_ledger.as_kb_dict()
    print(
        f"Flower simulation complete: final accuracy={round_logs[-1]['accuracy']:.2f}%, "
        f"verified={sum(r['verified'] for r in round_logs)}/{sum(r['total_clients'] for r in round_logs)}, "
        f"handshakes_by_round={hs_seq}, total_wire={tl['total_kb']:.2f} KB"
    )
    print("Saved flower_summary.csv")
    return round_logs


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL Flower Simulation (Hardened)")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "synthetic"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--clients", type=int, default=6)
    parser.add_argument("--top-k", type=float, default=0.20)
    parser.add_argument("--max-norm", type=float, default=DEFAULT_MAX_UPDATE_NORM)
    return parser.parse_args()


def main():
    args = parse_args()
    run_flower(
        dataset=args.dataset,
        alpha=args.alpha,
        num_clients=args.clients,
        num_rounds=args.rounds,
        top_k_ratio=args.top_k,
        max_update_norm=args.max_norm,
    )


if __name__ == "__main__":
    main()
