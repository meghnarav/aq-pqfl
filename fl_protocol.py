"""
The AQ-PQFL round protocol, shared by the Flower app and every benchmark script.

Protocol rules enforced here:
  - The server accepts only its own current key epoch, so rotation cannot be skipped.
  - Clients refuse any server broadcast that is not newer than the last one they
    accepted, or that was signed for another run or another client.
  - A client that fails, is rejected, or loses its session gets a fresh signed
    key-exchange key and the full model next round.
  - One accepted update per `client_id` per `round`, with identity taken from the
    verified signature, then L2 clipping and uniform-weight FedAvg (default), trimmed
    mean, or Krum.

Byte accounting covers the model, updates, keys, signatures, and packet framing in both
directions. Downlink is counted when sent and uplink when received, including rejected
traffic. Round and epoch numbers are signed but not counted (a few bytes per message).
"""

import hashlib
import math
import os
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np
import torch
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from flwr.common import ConfigRecord, FitIns, Parameters, RecordDict, Scalar

from accounting import ByteLedger
from compression import (
    compress_gradients,
    count_radio_frames,
    decompress_gradients,
    serialize_raw_gradients,
)
from pqc_crypto import (
    KEMServer,
    NONCE_BYTES,
    PROTOCOL_VERSION,
    PacketHeader,
    ReplayProtectionCache,
    Signer,
    TAG_BYTES,
    derive_session_key,
    kem_encapsulate,
    split_packet,
)


KEM_ALG = "ML-KEM-768"
SIG_ALG = "ML-DSA-65"
ROTATION_INTERVAL = 5
DEFAULT_MAX_UPDATE_NORM = 5.0
AGGREGATORS = ("mean", "trimmed_mean", "krum")
SESSION_RECORD_KEY = "aqpqfl_session"
FRESHNESS_RECORD_KEY = "aqpqfl_last_broadcast"
MODEL_RECORD_KEY = "aqpqfl_model"
PAYLOAD_TENSOR_TYPE = "aqpqfl.bytes"


@dataclass(frozen=True)
class Suite:
    """Key exchange and signature algorithms. `sig_alg=None` turns all authentication off."""

    kem_alg: str
    sig_alg: str | None


POST_QUANTUM = Suite(KEM_ALG, SIG_ALG)
CLASSICAL = Suite("X25519", "Ed25519")
UNAUTHENTICATED = Suite("X25519", None)  # attack-evaluation baseline only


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


def provision_client_identities(
    num_clients: int, sig_alg: str = SIG_ALG
) -> tuple[dict[str, bytes], dict[int, bytes]]:
    """Trusted server-side enrollment returning (trusted_pk_registry, client_sks)."""
    trusted_registry: dict[str, bytes] = {}
    client_secret_keys: dict[int, bytes] = {}
    for cid in range(num_clients):
        signer = Signer(sig_alg)
        trusted_registry[f"client-{cid}"] = signer.public_key
        client_secret_keys[cid] = signer.export_secret_key()
    return trusted_registry, client_secret_keys


def _opaque_parameters(chunks: list[bytes]) -> Parameters:
    """Wraps protocol bytes so Flower carries them unchanged (no NumPy or base64 re-encoding)."""
    return Parameters(tensors=list(chunks), tensor_type=PAYLOAD_TENSOR_TYPE)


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
    sig_alg: str | None = SIG_ALG,
) -> bytes:
    """
    Client-side check of the broadcast model and, when present, the server's
    key-exchange public key. `last_round` and `last_key_epoch` describe the newest
    broadcast this client has accepted. Returns the verified model hash, or raises
    ValueError if the broadcast is stale or not signed for this run and client.
    """
    if server_round <= last_round:
        raise ValueError(f"Stale server broadcast: round {server_round} <= {last_round}")
    if key_epoch < last_key_epoch:
        raise ValueError(f"Stale server key epoch: {key_epoch} < {last_key_epoch}")

    model_hash = compute_model_hash(parameters)
    if sig_alg is None:
        return model_hash
    mdl_ok, _ = Signer.verify_server_model(
        server_round, key_epoch, model_hash, model_sig, server_public_key, sig_alg=sig_alg, run_id=run_id
    )
    if not mdl_ok:
        raise ValueError("Invalid server signature on global model")

    if server_kem_pk is not None:
        if kem_pk_sig is None:
            raise ValueError("Missing server signature on key-exchange public key")
        kem_ok, _ = Signer.verify_server_kem_pk(
            server_round, key_epoch, target_id, server_kem_pk, kem_pk_sig, server_public_key,
            sig_alg=sig_alg, run_id=run_id,
        )
        if not kem_ok:
            raise ValueError("Invalid server signature on key-exchange public key")
    return model_hash


def client_round(
    tensors: list[bytes],
    config: dict[str, Scalar],
    *,
    client_state: RecordDict,
    client_id: str,
    target_id: str,
    secret_key: bytes | None,
    server_public_key: bytes | None,
    run_id: bytes,
    expected_shapes: dict[str, tuple[int, ...]],
    train_fn: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]],
    top_k_ratio: float = 0.20,
    quantize_int8: bool = True,
    suite: Suite = POST_QUANTUM,
    downlink_mode: str = "float32",
) -> list[bytes]:
    """
    One client round: verify the broadcast, train, then encrypt and sign the update.
    `target_id` is the client's own transport identity, never a value from the message.
    """
    if len(tensors) != 1:
        raise ValueError("Expected exactly one compressed model blob")
    server_round = int(config["server_round"])
    key_epoch = int(config["key_epoch"])
    server_kem_pk = config.get("server_kem_pk")
    weights = decompress_gradients(tensors[0], expected_shapes=expected_shapes)
    if "base_round" in config:
        # The blob is a change to the model from `base_round`. The signature check below
        # covers the reconstructed model, so a wrong base cannot go unnoticed.
        cached = client_state.config_records.get(MODEL_RECORD_KEY)
        if cached is None or int(cached["round"]) != int(config["base_round"]):
            raise ValueError("Downlink delta does not apply to this client's cached model")
        base = decompress_gradients(cached["model"], expected_shapes=expected_shapes)
        weights = {k: base[k] + weights[k] for k in base}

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
        sig_alg=suite.sig_alg,
    )
    client_state.config_records[FRESHNESS_RECORD_KEY] = ConfigRecord(
        {"round": server_round, "key_epoch": key_epoch}
    )
    if downlink_mode == "int8":
        client_state.config_records[MODEL_RECORD_KEY] = ConfigRecord(
            {"round": server_round, "model": serialize_raw_gradients(weights)}
        )

    # An authenticated key-exchange key always means "start a new session".
    kem_ct = b""
    if server_kem_pk is not None:
        kem_ct, shared_secret = kem_encapsulate(suite.kem_alg, server_kem_pk)
        kem_ct_hash = hashlib.sha256(kem_ct).digest()
        session_key = derive_session_key(
            shared_secret, kem_alg=suite.kem_alg, protocol_version=PROTOCOL_VERSION, key_epoch=key_epoch
        )
        client_state.config_records[SESSION_RECORD_KEY] = ConfigRecord(
            {"key_epoch": key_epoch, "session_key": session_key, "kem_ct_hash": kem_ct_hash}
        )
    else:
        rec = client_state.config_records.get(SESSION_RECORD_KEY)
        if rec is None or int(rec["key_epoch"]) != key_epoch:
            raise ValueError("No session for the current key epoch and no server key-exchange key received")
        session_key, kem_ct_hash = rec["session_key"], rec["kem_ct_hash"]

    compressed = compress_gradients(train_fn(weights), top_k_ratio=top_k_ratio, quantize_int8=quantize_int8)
    header_bytes = PacketHeader(
        version=PROTOCOL_VERSION,
        client_id=client_id,
        round=server_round,
        model_hash=model_hash,
        key_epoch=key_epoch,
        kem_ciphertext_hash=kem_ct_hash,
    ).to_bytes()
    nonce = os.urandom(NONCE_BYTES)
    packet = header_bytes + nonce + AESGCM(session_key).encrypt(nonce, compressed, header_bytes)
    signature = b""
    if suite.sig_alg is not None:
        signature, _ = Signer(suite.sig_alg, secret_key=secret_key).sign(packet)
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
    kem_servers: dict[str, KEMServer],
    session_keys: dict[str, tuple[int, bytes, bytes]],
    replay_cache: ReplayProtectionCache,
    expected_shapes: dict[str, tuple[int, ...]],
    max_update_norm: float = DEFAULT_MAX_UPDATE_NORM,
    suite: Suite = POST_QUANTUM,
) -> tuple[list[dict], list[float], dict]:
    """
    Server-side verification, deduplication, and L2 clipping of one round's updates.

    An update is accepted only if its signature matches the registry entry for its
    `client_id` (skipped by the `UNAUTHENTICATED` suite), it is that client's first this round, and its round, model
    hash, and key epoch are the server's current ones. `stats["ledger"]` counts every
    received byte before any check runs, so rejected traffic is included. Results are
    ordered by `client_id`, so arrival order cannot change the aggregate.
    """
    accepted: list[tuple[str, str, dict, float]] = []
    seen_cids_this_round: set[str] = set()
    rejected = 0
    rejected_bytes = 0
    duplicates_rejected = 0
    clipped_count = 0
    handshakes = 0
    ledger = ByteLedger()
    frames = 0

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
        frames += count_radio_frames(received)

        # Assume rejection until every check passes.
        rejected += 1
        rejected_bytes += received
        if header is None:
            continue

        # 1. Authenticate `header || nonce || ciphertext` against the trusted registry.
        verified_cid = header.client_id
        if suite.sig_alg is not None:
            candidate_pk = trusted_registry.get(verified_cid)
            if candidate_pk is None:
                continue
            sig_ok, _ = Signer.verify_packet(
                header_bytes, nonce, ciphertext, signature, candidate_pk, sig_alg=suite.sig_alg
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
                shared_secret = server_kem.decapsulate(kem_ct)
            except Exception:
                continue
            session_key = derive_session_key(
                shared_secret,
                kem_alg=suite.kem_alg,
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
            delta, was_clipped, orig_norm = clip_update_l2(delta, max_norm=max_update_norm)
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
        accepted.append((verified_cid, proxy_cid, delta, orig_norm))

    accepted.sort(key=lambda a: a[0])
    # Uniform weights: a client's claimed sample count is not something the server can check.
    weights = [1.0 / len(accepted) for _ in accepted]
    stats = {
        "verified": len(accepted),
        "rejected": rejected,
        "rejected_bytes": rejected_bytes,
        "duplicates_rejected": duplicates_rejected,
        "clipped": clipped_count,
        "total": len(submissions),
        "verified_cids": [a[0] for a in accepted],
        "verified_proxies": [a[1] for a in accepted],
        "update_norms": [a[3] for a in accepted],
        "handshakes": handshakes,
        "ledger": ledger,
        "frames": frames,
    }
    return [a[2] for a in accepted], weights, stats


def min_updates(aggregator: str, assumed_malicious: int) -> int:
    """Fewest updates for which the rule's guarantee against `assumed_malicious` clients holds."""
    return {"mean": 1, "trimmed_mean": 2 * assumed_malicious + 1, "krum": 2 * assumed_malicious + 3}[aggregator]


def robust_aggregate(
    deltas: list[dict], aggregator: str, assumed_malicious: int
) -> tuple[dict[str, torch.Tensor], int | None]:
    """
    Combines updates with a rule that tolerates `assumed_malicious` (f) bad ones. Returns
    the change and, for Krum, the index of the update it chose.

    - `trimmed_mean`: per coordinate, drops the f largest and f smallest values, then averages.
    - `krum`: uses the single update closest to its n - f - 2 nearest others (squared L2).
    """
    n, f = len(deltas), assumed_malicious
    if n < min_updates(aggregator, f):
        raise ValueError(f"{aggregator} with f={f} needs {min_updates(aggregator, f)} updates, got {n}")
    if aggregator == "trimmed_mean":
        return {
            k: torch.stack([d[k] for d in deltas]).sort(dim=0).values[f:n - f].mean(dim=0) for k in deltas[0]
        }, None
    if aggregator == "krum":
        flat = torch.stack([torch.cat([d[k].reshape(-1) for k in d]) for d in deltas]).to(torch.float64)
        distances = torch.stack([(flat - row).square().sum(dim=1) for row in flat])
        distances.fill_diagonal_(math.inf)
        scores = distances.sort(dim=1).values[:, :n - f - 2].sum(dim=1)
        selected = int(scores.argmin())
        return deltas[selected], selected
    raise ValueError(f"Not a robust aggregator: {aggregator}")


class ProtocolServer:
    """
    Server-side protocol state. The Flower app and the in-process simulator both use it,
    so every experiment measures the same messages.

    `confirmed_epochs[proxy]` is the last epoch for which that client delivered a
    verified update. Clients not confirmed for the current epoch are sent a KEM key.
    `rotation_interval=None` keeps one epoch for the whole run.

    With `downlink_mode="int8"`, clients that delivered a verified update last round get
    the INT8-quantized model change. Everyone else gets the full model.

    `aggregator` other than "mean" tolerates up to `assumed_malicious` bad clients. A round
    with too few updates for that guarantee leaves the model unchanged and is counted in
    `skipped_rounds`, because averaging instead would let an attacker switch the defense off.
    """

    def __init__(
        self,
        *,
        trusted_registry: dict[str, bytes],
        signer: Signer | None,
        run_id: bytes,
        rotation_interval: int | None = ROTATION_INTERVAL,
        max_update_norm: float = DEFAULT_MAX_UPDATE_NORM,
        suite: Suite = POST_QUANTUM,
        downlink_mode: str = "float32",
        aggregator: str = "mean",
        assumed_malicious: int = 1,
    ):
        if aggregator not in AGGREGATORS:
            raise ValueError(f"Unsupported aggregator: {aggregator}")
        if aggregator != "mean" and assumed_malicious < 1:
            raise ValueError(f"assumed_malicious must be >= 1 for {aggregator}, got {assumed_malicious}")
        if rotation_interval is not None and rotation_interval < 1:
            raise ValueError(f"rotation_interval must be >= 1 or None, got {rotation_interval}")
        if downlink_mode not in ("float32", "int8"):
            raise ValueError(f"Unsupported downlink_mode: {downlink_mode}")
        if (signer is None) != (suite.sig_alg is None):
            raise ValueError("A server signer is required exactly when the suite has signatures")
        self.trusted_registry = trusted_registry
        self.signer = signer
        self.run_id = run_id
        self.rotation_interval = rotation_interval
        self.max_update_norm = max_update_norm
        self.suite = suite
        self.downlink_mode = downlink_mode
        self.aggregator = aggregator
        self.assumed_malicious = assumed_malicious
        self.skipped_rounds = 0
        self.krum_selected: int | None = None  # index into the last round's accepted updates
        self.server_round = 0
        self.key_epoch = 0
        self.model_hash = b""
        self.expected_shapes: dict[str, tuple[int, ...]] = {}
        self.sampled: list[str] = []
        self.kem_servers: dict[str, KEMServer] = {}
        self.session_keys: dict[str, tuple[int, bytes, bytes]] = {}
        self.confirmed_epochs: dict[str, int] = {}
        self.last_verified_round: dict[str, int] = {}
        self._model_delta: tuple[int, bytes] | None = None  # (base round, INT8 blob)
        self.replay_cache = ReplayProtectionCache()
        self._broadcast_ledger = ByteLedger()
        self._broadcast_frames = 0

    def open_round(
        self, server_round: int, weights: dict[str, torch.Tensor], proxy_cids: list[str]
    ) -> dict[str, FitIns]:
        """Builds one signed broadcast per sampled client and counts its bytes as sent."""
        self.server_round = server_round
        self.key_epoch = 1 if self.rotation_interval is None else (server_round - 1) // self.rotation_interval + 1
        self.expected_shapes = {k: tuple(v.shape) for k, v in weights.items()}
        self.model_hash = compute_model_hash([v.detach().cpu().numpy() for v in weights.values()])
        self.sampled = list(proxy_cids)
        self._broadcast_ledger = ByteLedger()
        self._broadcast_frames = 0

        full_model = compress_gradients(weights, top_k_ratio=1.0, quantize_int8=False)
        model_sig = b""
        if self.signer is not None:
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
            model_blob = full_model
            if self._model_delta is not None:
                base_round, delta_blob = self._model_delta
                if base_round == server_round - 1 and self.last_verified_round.get(proxy_cid) == base_round:
                    model_blob = delta_blob
                    config["base_round"] = base_round
            kem_pk, kem_pk_sig = b"", b""
            if self.confirmed_epochs.get(proxy_cid) != self.key_epoch:
                server_kem = KEMServer(self.suite.kem_alg)
                kem_pk = server_kem.public_key
                if self.signer is not None:
                    kem_pk_sig, _ = self.signer.sign_server_kem_pk(
                        server_round, self.key_epoch, proxy_cid, kem_pk, run_id=self.run_id
                    )
                self.kem_servers[proxy_cid] = server_kem
                config["server_kem_pk"] = kem_pk
                config["server_kem_pk_sig"] = kem_pk_sig
            broadcasts[proxy_cid] = FitIns(_opaque_parameters([model_blob]), config)

            entry = self._broadcast_ledger.add(
                downlink_model_bytes=len(model_blob),
                kem_handshake_bytes=len(kem_pk),
                dsa_signature_bytes=len(model_sig) + len(kem_pk_sig),
            )
            self._broadcast_frames += count_radio_frames(entry["total_wire_bytes"])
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
            suite=self.suite,
        )
        # Anyone sampled but not verified may have lost its session, so offer a new key next time.
        for proxy_cid in self.sampled:
            if proxy_cid in stats["verified_proxies"]:
                self.confirmed_epochs[proxy_cid] = self.key_epoch
                self.last_verified_round[proxy_cid] = self.server_round
            else:
                self.confirmed_epochs.pop(proxy_cid, None)

        stats["ledger"].add_entry(self._broadcast_ledger.as_bytes_dict())
        stats["frames"] += self._broadcast_frames
        stats["sampled"] = len(self.sampled)
        stats["failures"] = len(self.sampled) - len(replies)
        return deltas, weights, stats

    def apply_updates(
        self, weights: dict[str, torch.Tensor], deltas: list[dict], agg_weights: list[float]
    ) -> dict[str, torch.Tensor]:
        """
        Aggregation step. Pass the result to the next `open_round` unchanged. In INT8 mode the
        server applies the same quantized change it will send, so clients cannot drift from it.
        """
        self.krum_selected = None
        if not deltas:
            return weights
        if self.aggregator == "mean":
            change = {k: sum(w * d[k] for w, d in zip(agg_weights, deltas)) for k in weights}
        elif len(deltas) < min_updates(self.aggregator, self.assumed_malicious):
            self.skipped_rounds += 1
            return weights
        else:
            change, self.krum_selected = robust_aggregate(deltas, self.aggregator, self.assumed_malicious)
        if self.downlink_mode == "int8":
            blob = compress_gradients(change, top_k_ratio=1.0, quantize_int8=True)
            change = decompress_gradients(blob, expected_shapes=self.expected_shapes)
            self._model_delta = (self.server_round, blob)
        return {k: v.to(torch.float32) + change[k] for k, v in weights.items()}
