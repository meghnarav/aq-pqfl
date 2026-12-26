"""
Issue #4: Hardened Flower (`flwr`) Simulation Integration for AQ-PQFL.

Protocol rules enforced here:
  - The server accepts only its own current key epoch, so rotation cannot be skipped.
  - Clients refuse any server broadcast that is not newer than the last one they
    accepted, or that was signed for another run or another client.
  - A client that fails, is rejected, or loses its session gets a fresh signed
    `ML-KEM-768` key next round. Client failures never abort training.
  - One accepted update per `client_id` per `round`, with identity taken from the
    verified `ML-DSA-65` signature, then L2 clipping and uniform-weight FedAvg.

Byte accounting: the model and updates travel as the compressed bytes that are
counted. Downlink is counted when sent and uplink when received, including rejected
traffic. `Flower Serialized (KB)` is measured separately from the protobuf messages.

Outputs: flower_summary.csv
"""

import argparse
import csv
import hashlib
import math
import os
from collections import OrderedDict
from typing import Callable, Dict, List

import numpy as np
import oqs
import torch
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from flwr.client import Client, ClientApp
from flwr.common import (
    Code,
    ConfigRecord,
    Context,
    FitIns,
    FitRes,
    Parameters,
    RecordDict,
    Scalar,
    Status,
    ndarrays_to_parameters,
)
from flwr.common.serde import recorddict_to_proto
from flwr.compat.common.recorddict_compat import fitins_to_recorddict, fitres_to_recorddict
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.simulation import run_simulation

from accounting import ACCOUNTING_CSV_COLUMNS, ByteLedger
from compression import compress_gradients, decompress_gradients, profile_iot_radio
from model_and_data import load_federated_dataset
from pqc_crypto import (
    MLDSASigner,
    PROTOCOL_VERSION,
    RUN_ID_BYTES,
    TAG_BYTES,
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
FRESHNESS_RECORD_KEY = "aqpqfl_last_broadcast"
PAYLOAD_TENSOR_TYPE = "aqpqfl.bytes"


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


def _opaque_parameters(chunks: list[bytes]) -> Parameters:
    """Wraps protocol bytes so Flower carries them unchanged (no NumPy or base64 re-encoding)."""
    return Parameters(tensors=list(chunks), tensor_type=PAYLOAD_TENSOR_TYPE)


def make_fit_res(tensors: list[bytes], num_examples: int) -> FitRes:
    """Builds a client reply holding only `[packet, signature]` plus `kem_ct` on a rekey."""
    return FitRes(
        status=Status(code=Code.OK, message=""),
        parameters=_opaque_parameters(tensors),
        num_examples=num_examples,
        metrics={},
    )


def serialized_fitins_bytes(ins: FitIns) -> int:
    """Protobuf size of a server-to-client message, measured independently of `ByteLedger`."""
    return int(recorddict_to_proto(fitins_to_recorddict(ins, keep_input=True)).ByteSize())


def serialized_fitres_bytes(res: FitRes) -> int:
    """Protobuf size of a client-to-server message, measured independently of `ByteLedger`."""
    return int(recorddict_to_proto(fitres_to_recorddict(res, keep_input=True)).ByteSize())


def verify_server_broadcast(
    *,
    server_round: int,
    key_epoch: int,
    target_id: str,
    parameters: List[np.ndarray],
    model_sig: bytes,
    server_kem_pk: bytes | None,
    kem_pk_sig: bytes | None,
    server_public_key: bytes,
    run_id: bytes,
    last_round: int = 0,
    last_key_epoch: int = 0,
) -> bytes:
    """
    Client-side check of the broadcast model and, when present, the server's
    `ML-KEM-768` public key. `last_round` and `last_key_epoch` describe the newest
    broadcast this client has accepted. Returns the verified model hash, or raises
    ValueError if the broadcast is stale or not signed for this run and client.
    """
    if server_round <= last_round:
        raise ValueError(f"Stale server broadcast: round {server_round} <= {last_round}")
    if key_epoch < last_key_epoch:
        raise ValueError(f"Stale server key epoch: {key_epoch} < {last_key_epoch}")

    model_hash = compute_model_hash(parameters)
    mdl_ok, _ = MLDSASigner.verify_server_model(
        server_round, key_epoch, model_hash, model_sig, server_public_key, sig_alg=SIG_ALG, run_id=run_id
    )
    if not mdl_ok:
        raise ValueError("Invalid server ML-DSA-65 signature on global model")

    if server_kem_pk is not None:
        if kem_pk_sig is None:
            raise ValueError("Missing server signature on ML-KEM-768 public key")
        kem_ok, _ = MLDSASigner.verify_server_kem_pk(
            server_round, key_epoch, target_id, server_kem_pk, kem_pk_sig, server_public_key,
            sig_alg=SIG_ALG, run_id=run_id,
        )
        if not kem_ok:
            raise ValueError("Invalid server ML-DSA-65 signature on ML-KEM-768 public key")
    return model_hash


def client_round(
    tensors: list[bytes],
    config: dict[str, Scalar],
    *,
    client_state: RecordDict,
    client_id: str,
    target_id: str,
    secret_key: bytes,
    server_public_key: bytes,
    run_id: bytes,
    expected_shapes: dict[str, tuple[int, ...]],
    train_fn: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]],
    top_k_ratio: float = 0.20,
) -> list[bytes]:
    """
    One client round: verify the broadcast, train, then encrypt and sign the update.
    `target_id` is the client's own transport identity, never a value from the message.
    """
    # Imported here because Ray pickles this function by value when the file runs as a
    # script, and the compiled AESGCM class does not survive that.
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if len(tensors) != 1:
        raise ValueError("Expected exactly one compressed model blob")
    server_round = int(config["server_round"])
    key_epoch = int(config["key_epoch"])
    server_kem_pk = config.get("server_kem_pk")
    weights = decompress_gradients(tensors[0], expected_shapes=expected_shapes)

    last = client_state.config_records.get(FRESHNESS_RECORD_KEY)
    model_hash = verify_server_broadcast(
        server_round=server_round,
        key_epoch=key_epoch,
        target_id=target_id,
        parameters=[v.numpy() for v in weights.values()],
        model_sig=config["model_sig"],
        server_kem_pk=server_kem_pk,
        kem_pk_sig=config.get("server_kem_pk_sig"),
        server_public_key=server_public_key,
        run_id=run_id,
        last_round=int(last["round"]) if last is not None else 0,
        last_key_epoch=int(last["key_epoch"]) if last is not None else 0,
    )
    client_state.config_records[FRESHNESS_RECORD_KEY] = ConfigRecord(
        {"round": server_round, "key_epoch": key_epoch}
    )

    # An authenticated KEM key always means "start a new session".
    kem_ct = b""
    if server_kem_pk is not None:
        kem_ct, shared_secret = oqs.KeyEncapsulation(KEM_ALG).encap_secret(server_kem_pk)
        kem_ct_hash = hashlib.sha256(kem_ct).digest()
        session_key = derive_session_key(
            shared_secret, kem_alg=KEM_ALG, protocol_version=PROTOCOL_VERSION, key_epoch=key_epoch
        )
        client_state.config_records[SESSION_RECORD_KEY] = ConfigRecord(
            {"key_epoch": key_epoch, "session_key": session_key, "kem_ct_hash": kem_ct_hash}
        )
    else:
        rec = client_state.config_records.get(SESSION_RECORD_KEY)
        if rec is None or int(rec["key_epoch"]) != key_epoch:
            raise ValueError("No session for the current key epoch and no server ML-KEM-768 key received")
        session_key, kem_ct_hash = rec["session_key"], rec["kem_ct_hash"]

    compressed = compress_gradients(train_fn(weights), top_k_ratio=top_k_ratio, quantize_int8=True)
    header_bytes = PacketHeader(
        version=PROTOCOL_VERSION,
        client_id=client_id,
        round=server_round,
        model_hash=model_hash,
        key_epoch=key_epoch,
        kem_ciphertext_hash=kem_ct_hash,
    ).to_bytes()
    nonce = os.urandom(12)
    packet = header_bytes + nonce + AESGCM(session_key).encrypt(nonce, compressed, header_bytes)
    signature = oqs.Signature(SIG_ALG, secret_key=secret_key).sign(packet)
    return [packet, signature] + ([kem_ct] if kem_ct else [])


def _split_submission(proxy_cid: str, tensors: list[bytes]) -> dict:
    """Maps reply tensors to named fields. A wrong tensor count becomes one unparseable packet."""
    if len(tensors) not in (2, 3):
        return {"proxy_cid": proxy_cid, "packet": b"".join(tensors), "signature": b"", "kem_ct": b""}
    return {
        "proxy_cid": proxy_cid,
        "packet": tensors[0],
        "signature": tensors[1],
        "kem_ct": tensors[2] if len(tensors) == 3 else b"",
    }


def verify_and_aggregate_round(
    server_round: int,
    expected_model_hash: bytes,
    submissions: list[dict],
    *,
    expected_key_epoch: int,
    trusted_registry: dict[str, bytes],
    kem_servers: dict[str, object],
    session_keys: dict[str, tuple[int, bytes, bytes]],
    replay_cache: ReplayProtectionCache,
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
    max_update_norm: float = DEFAULT_MAX_UPDATE_NORM,
) -> tuple[list[dict], list[float], dict]:
    """
    Server-side verification, deduplication, and L2 clipping of one round's updates.

    An update is accepted only if its ML-DSA-65 signature matches the registry entry
    for its `client_id`, it is that client's first this round, and its round, model
    hash, and key epoch are the server's current ones. `stats["ledger"]` counts every
    received byte before any check runs, so rejected traffic is included.
    """
    verified_deltas: list[dict] = []
    verified_cids: list[str] = []
    verified_proxies: list[str] = []
    seen_cids_this_round: set[str] = set()
    rejected = 0
    rejected_bytes = 0
    duplicates_rejected = 0
    clipped_count = 0
    handshakes = 0
    ledger = ByteLedger()
    fragments = 0
    energy_mj = 0.0

    for sub in submissions:
        packet, signature, kem_ct = sub["packet"], sub["signature"], sub["kem_ct"]
        proxy_cid = str(sub["proxy_cid"])
        received = len(packet) + len(signature) + len(kem_ct)
        try:
            header, header_bytes, nonce, ciphertext = split_packet(packet)
            framing = len(header_bytes) + len(nonce) + TAG_BYTES
        except ValueError:
            header, framing = None, 0

        ledger.add(
            uplink_payload_bytes=len(packet) - framing,
            kem_handshake_bytes=len(kem_ct),
            dsa_signature_bytes=len(signature),
            aead_framing_bytes=framing,
        )
        radio = profile_iot_radio(received, mtu_bytes=127)
        fragments += int(radio["mtu_fragments"])
        energy_mj += float(radio["radio_energy_mj"])

        # Assume rejection until every check passes.
        rejected += 1
        rejected_bytes += received
        if header is None:
            continue

        # 1. Authenticate `header || nonce || ciphertext` against the trusted registry.
        verified_cid = header.client_id
        candidate_pk = trusted_registry.get(verified_cid)
        if candidate_pk is None:
            continue
        sig_ok, _ = MLDSASigner.verify_packet(
            header_bytes, nonce, ciphertext, signature, candidate_pk, sig_alg=SIG_ALG
        )
        if not sig_ok:
            continue

        # 2. One update per client_id per round, even with a fresh nonce.
        if verified_cid in seen_cids_this_round:
            duplicates_rejected += 1
            continue

        # 3. Round, model, and key epoch must be the server's current ones.
        if (
            header.round != server_round
            or header.model_hash != expected_model_hash
            or header.key_epoch != expected_key_epoch
        ):
            continue

        # 4. Reject exact packet replays.
        if replay_cache.has_seen(header, nonce):
            continue

        # 5. Get the session key: decapsulate on a rekey, otherwise use the cached session.
        if kem_ct:
            server_kem = kem_servers.get(proxy_cid)
            if server_kem is None or hashlib.sha256(kem_ct).digest() != header.kem_ciphertext_hash:
                continue
            try:
                shared_secret = server_kem.decap_secret(kem_ct)
            except Exception:
                continue
            session_key = derive_session_key(
                shared_secret,
                kem_alg=KEM_ALG,
                protocol_version=PROTOCOL_VERSION,
                key_epoch=header.key_epoch,
            )
        else:
            cached = session_keys.get(verified_cid)
            if cached is None:
                continue
            cached_epoch, session_key, cached_ct_hash = cached
            if header.key_epoch != cached_epoch or header.kem_ciphertext_hash != cached_ct_hash:
                continue

        # 6. Decrypt with the header as AAD, decode strictly, and clip.
        try:
            compressed = AESGCM(session_key).decrypt(nonce, ciphertext, header_bytes)
            delta = decompress_gradients(compressed, expected_shapes=expected_shapes)
            delta, was_clipped, _orig_norm = clip_update_l2(delta, max_norm=max_update_norm)
        except Exception:
            continue

        rejected -= 1
        rejected_bytes -= received
        if kem_ct:
            session_keys[verified_cid] = (header.key_epoch, session_key, header.kem_ciphertext_hash)
            handshakes += 1
        clipped_count += int(was_clipped)
        seen_cids_this_round.add(verified_cid)
        replay_cache.record(header, nonce)
        verified_deltas.append(delta)
        verified_cids.append(verified_cid)
        verified_proxies.append(proxy_cid)

    weights = [1.0 / len(verified_deltas)] * len(verified_deltas) if verified_deltas else []
    stats = {
        "verified": len(verified_deltas),
        "rejected": rejected,
        "rejected_bytes": rejected_bytes,
        "duplicates_rejected": duplicates_rejected,
        "clipped": clipped_count,
        "total": len(submissions),
        "verified_cids": verified_cids,
        "verified_proxies": verified_proxies,
        "handshakes": handshakes,
        "ledger": ledger,
        "mtu_fragments": fragments,
        "energy_mj": round(energy_mj, 2),
    }
    return verified_deltas, weights, stats


class ProtocolServer:
    """
    Server-side protocol state, independent of Flower so it can be tested in process.

    `confirmed_epochs[proxy]` is the last epoch for which that client delivered a
    verified update. Clients not confirmed for the current epoch are sent a KEM key.
    """

    def __init__(
        self,
        *,
        trusted_registry: dict[str, bytes],
        signer: MLDSASigner,
        run_id: bytes,
        rotation_interval: int = ROTATION_INTERVAL,
        max_update_norm: float = DEFAULT_MAX_UPDATE_NORM,
    ):
        self.trusted_registry = trusted_registry
        self.signer = signer
        self.run_id = run_id
        self.rotation_interval = rotation_interval
        self.max_update_norm = max_update_norm
        self.server_round = 0
        self.key_epoch = 0
        self.model_hash = b""
        self.expected_shapes: dict[str, tuple[int, ...]] = {}
        self.sampled: list[str] = []
        self.kem_servers: dict[str, oqs.KeyEncapsulation] = {}
        self.kem_public_keys: dict[str, bytes] = {}
        self.session_keys: dict[str, tuple[int, bytes, bytes]] = {}
        self.confirmed_epochs: dict[str, int] = {}
        self.replay_cache = ReplayProtectionCache()
        self._broadcast_ledger = ByteLedger()
        self._broadcast_fragments = 0
        self._broadcast_energy_mj = 0.0

    def open_round(
        self, server_round: int, weights: dict[str, torch.Tensor], proxy_cids: list[str]
    ) -> dict[str, FitIns]:
        """Builds one signed broadcast per sampled client and counts its bytes as sent."""
        self.server_round = server_round
        self.key_epoch = (server_round - 1) // self.rotation_interval + 1
        self.expected_shapes = {k: tuple(v.shape) for k, v in weights.items()}
        self.model_hash = compute_model_hash([v.detach().cpu().numpy() for v in weights.values()])
        self.sampled = list(proxy_cids)
        self._broadcast_ledger = ByteLedger()
        self._broadcast_fragments = 0
        self._broadcast_energy_mj = 0.0

        model_blob = compress_gradients(weights, top_k_ratio=1.0, quantize_int8=False)
        model_sig, _ = self.signer.sign_server_model(
            server_round, self.key_epoch, self.model_hash, run_id=self.run_id
        )
        broadcasts: dict[str, FitIns] = {}
        for proxy_cid in proxy_cids:
            config: Dict[str, Scalar] = {
                "server_round": server_round,
                "key_epoch": self.key_epoch,
                "model_sig": model_sig,
            }
            kem_pk, kem_pk_sig = b"", b""
            if self.confirmed_epochs.get(proxy_cid) != self.key_epoch:
                server_kem = oqs.KeyEncapsulation(KEM_ALG)
                kem_pk = server_kem.generate_keypair()
                kem_pk_sig, _ = self.signer.sign_server_kem_pk(
                    server_round, self.key_epoch, proxy_cid, kem_pk, run_id=self.run_id
                )
                self.kem_servers[proxy_cid] = server_kem
                self.kem_public_keys[proxy_cid] = kem_pk
                config["server_kem_pk"] = kem_pk
                config["server_kem_pk_sig"] = kem_pk_sig
            broadcasts[proxy_cid] = FitIns(_opaque_parameters([model_blob]), config)

            entry = self._broadcast_ledger.add(
                downlink_model_bytes=len(model_blob),
                kem_handshake_bytes=len(kem_pk),
                dsa_signature_bytes=len(model_sig) + len(kem_pk_sig),
            )
            radio = profile_iot_radio(entry["total_wire_bytes"], mtu_bytes=127)
            self._broadcast_fragments += int(radio["mtu_fragments"])
            self._broadcast_energy_mj += float(radio["radio_energy_mj"])
        return broadcasts

    def close_round(self, replies: dict[str, list[bytes]]) -> tuple[list[dict], list[float], dict]:
        """Verifies the replies that arrived. Sampled clients without one count as failures."""
        deltas, weights, stats = verify_and_aggregate_round(
            server_round=self.server_round,
            expected_model_hash=self.model_hash,
            submissions=[_split_submission(cid, tensors) for cid, tensors in replies.items()],
            expected_key_epoch=self.key_epoch,
            trusted_registry=self.trusted_registry,
            kem_servers=self.kem_servers,
            session_keys=self.session_keys,
            replay_cache=self.replay_cache,
            expected_shapes=self.expected_shapes,
            max_update_norm=self.max_update_norm,
        )
        # Anyone sampled but not verified may have lost its session, so offer a new key next time.
        for proxy_cid in self.sampled:
            if proxy_cid in stats["verified_proxies"]:
                self.confirmed_epochs[proxy_cid] = self.key_epoch
            else:
                self.confirmed_epochs.pop(proxy_cid, None)

        stats["ledger"].add_entry(self._broadcast_ledger.as_bytes_dict())
        stats["mtu_fragments"] += self._broadcast_fragments
        stats["energy_mj"] = round(stats["energy_mj"] + self._broadcast_energy_mj, 2)
        stats["sampled"] = len(self.sampled)
        stats["failures"] = len(self.sampled) - len(replies)
        return deltas, weights, stats


def _build_client_app(
    dataset: str,
    alpha: float,
    num_clients: int,
    top_k_ratio: float,
    client_secret_keys: dict[int, bytes],
    server_public_key: bytes,
    run_id: bytes,
    seed: int,
    drop: frozenset[tuple[int, int]],
) -> ClientApp:
    def client_fn(context: Context):
        cid = int(context.node_config["partition-id"])
        data = load_federated_dataset(
            dataset=dataset, num_clients=num_clients, alpha=alpha, seed=seed
        )
        model = data["model_fn"]()
        loader = data["client_loaders"][cid]

        def train_fn(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            model.load_state_dict(weights)
            return train_local_client(model, loader, epochs=data["local_epochs"], lr=data["lr"])

        class AQPQFLClient(Client):
            # Unannotated: Ray's pickling does not carry names used only in annotations here.
            def fit(self, ins):
                if (cid, int(ins.config["server_round"])) in drop:
                    raise ConnectionError(f"Simulated dropout of client {cid}")
                tensors = client_round(
                    ins.parameters.tensors,
                    ins.config,
                    client_state=context.state,
                    client_id=f"client-{cid}",
                    target_id=str(context.node_id),
                    secret_key=client_secret_keys[cid],
                    server_public_key=server_public_key,
                    run_id=run_id,
                    expected_shapes={k: tuple(v.shape) for k, v in model.state_dict().items()},
                    train_fn=train_fn,
                    top_k_ratio=top_k_ratio,
                )
                return make_fit_res(tensors, len(loader.dataset))

        return AQPQFLClient()

    return ClientApp(client_fn=client_fn)


def run_flower(
    dataset: str = "mnist",
    alpha: float = 0.5,
    num_clients: int = 6,
    num_rounds: int = 8,
    top_k_ratio: float = 0.20,
    max_update_norm: float = DEFAULT_MAX_UPDATE_NORM,
    seed: int = 42,
    drop: frozenset[tuple[int, int]] = frozenset(),
    output_csv: str | None = "flower_summary.csv",
):
    """Runs the simulation. `drop` lists `(client, round)` pairs that fail instead of replying."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    init_data = load_federated_dataset(
        dataset=dataset, num_clients=num_clients, alpha=alpha, seed=seed
    )
    eval_model = init_data["model_fn"]()
    test_loader = init_data["test_loader"]

    # Trusted orchestrator provisions identities and the run id to clients out of band.
    trusted_registry, client_secret_keys = provision_client_identities(num_clients)
    server_signer = MLDSASigner(SIG_ALG)
    run_id = os.urandom(RUN_ID_BYTES)
    protocol = ProtocolServer(
        trusted_registry=trusted_registry,
        signer=server_signer,
        run_id=run_id,
        max_update_norm=max_update_norm,
    )
    round_logs: list[dict] = []
    total_ledger = ByteLedger()
    downlink_serialized = {"bytes": 0}

    class AQPQFLFedAvg(FedAvg):
        def configure_fit(self, server_round, parameters, client_manager):
            sampled = [proxy for proxy, _ in super().configure_fit(server_round, parameters, client_manager)]
            broadcasts = protocol.open_round(
                server_round, eval_model.state_dict(), [proxy.cid for proxy in sampled]
            )
            downlink_serialized["bytes"] = sum(serialized_fitins_bytes(i) for i in broadcasts.values())
            return [(proxy, broadcasts[proxy.cid]) for proxy in sampled]

        def aggregate_fit(self, server_round, results, failures):
            for failure in failures:
                reason = str(failure).split("Message: ")[-1].splitlines()[0][:200]
                print(f"WARNING: client failure in round {server_round}: {reason}")

            serialized = downlink_serialized["bytes"] + sum(serialized_fitres_bytes(r) for _, r in results)
            deltas, weights, stats = protocol.close_round(
                {proxy.cid: fit_res.parameters.tensors for proxy, fit_res in results}
            )
            if deltas:
                state = eval_model.state_dict()
                eval_model.load_state_dict(
                    {k: v + sum(w * d[k] for w, d in zip(weights, deltas)) for k, v in state.items()}
                )

            total_ledger.add_entry(stats["ledger"].as_bytes_dict())
            acc = evaluate_global(eval_model, test_loader)
            round_logs.append({
                "round": server_round,
                "accuracy": round(acc, 2),
                "serialized_bytes": serialized,
                **{k: stats[k] for k in (
                    "verified", "sampled", "failures", "rejected", "clipped",
                    "handshakes", "ledger", "mtu_fragments", "energy_mj",
                )},
            })
            return ndarrays_to_parameters(get_parameters(eval_model)), {"accuracy": acc}

    def server_fn(context: Context):
        strategy = AQPQFLFedAvg(
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=num_clients,
            min_available_clients=num_clients,
            initial_parameters=ndarrays_to_parameters(get_parameters(eval_model)),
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
        run_id=run_id,
        seed=seed,
        drop=drop,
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

    # Single failures are tolerated, but a run where nothing ever verified is a bug, not a result.
    if not any(r["verified"] for r in round_logs):
        raise RuntimeError("No client update was ever verified; see the warnings above")

    if output_csv is not None:
        with open(output_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["Round", "Accuracy (%)", "ML-DSA-65 Verified", "Total Clients", "ML-KEM-768 Handshakes", "Clipped Updates"]
                + ACCOUNTING_CSV_COLUMNS
                + ["127B MTU Fragments", "Radio Energy (mJ)", "Client Failures", "Rejected Updates", "Flower Serialized (KB)"]
            )
            for r in round_logs:
                writer.writerow(
                    [r["round"], r["accuracy"], r["verified"], r["sampled"], r["handshakes"], r["clipped"]]
                    + r["ledger"].as_kb_row()
                    + [r["mtu_fragments"], r["energy_mj"], r["failures"], r["rejected"], round(r["serialized_bytes"] / 1024.0, 2)]
                )

    print("\n" + "=" * 136)
    print(
        f"{'Rnd':>3} | {'Acc %':>6} | {'Verified':>8} | {'HS':>2} | {'Fail':>4} | {'Rej':>3} | "
        f"{'Up KB':>7} | {'Down KB':>8} | {'KEM KB':>6} | {'DSA KB':>6} | {'AEAD KB':>7} | {'Total KB':>8} | {'Flower KB':>9}"
    )
    print("-" * 136)
    for r in round_logs:
        l = r["ledger"].as_kb_dict()
        print(
            f"{r['round']:>3d} | {r['accuracy']:>6.2f} | {r['verified']:>3d}/{r['sampled']:<4d} | "
            f"{r['handshakes']:>2d} | {r['failures']:>4d} | {r['rejected']:>3d} | {l['uplink_kb']:>7.2f} | {l['downlink_kb']:>8.2f} | "
            f"{l['kem_kb']:>6.2f} | {l['dsa_kb']:>6.2f} | {l['aead_kb']:>7.2f} | {l['total_kb']:>8.2f} | {r['serialized_bytes'] / 1024.0:>9.2f}"
        )
    print("=" * 136)
    hs_seq = [r["handshakes"] for r in round_logs]
    tl = total_ledger.as_kb_dict()
    print(
        f"Flower simulation complete: final accuracy={round_logs[-1]['accuracy']:.2f}%, "
        f"verified={sum(r['verified'] for r in round_logs)}/{sum(r['sampled'] for r in round_logs)}, "
        f"handshakes_by_round={hs_seq}, total_wire={tl['total_kb']:.2f} KB, "
        f"flower_serialized={sum(r['serialized_bytes'] for r in round_logs) / 1024.0:.2f} KB"
    )
    if output_csv is not None:
        print(f"Saved {output_csv}")
    return round_logs


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL Flower Simulation (Hardened)")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "synthetic"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--clients", type=int, default=6)
    parser.add_argument("--top-k", type=float, default=0.20)
    parser.add_argument("--max-norm", type=float, default=DEFAULT_MAX_UPDATE_NORM)
    parser.add_argument(
        "--drop",
        type=str,
        default="",
        help="Simulated failures as client:round pairs, e.g. '0:6,2:3'",
    )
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
        drop=frozenset(
            (int(c), int(r)) for c, r in (pair.split(":") for pair in args.drop.split(",") if pair)
        ),
    )


if __name__ == "__main__":
    main()
