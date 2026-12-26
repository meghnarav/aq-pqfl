"""
Post-Quantum & Classical Cryptographic Layer for AQ-PQFL.
Implements:
1. NIST FIPS 203 (ML-KEM-512 / ML-KEM-768) via liboqs with HKDF-SHA256 key derivation.
2. Explicit authenticated packet header (`version`, `client_id`, `round`, `model_hash`,
   `key_epoch`, `kem_ciphertext_hash`) bound as AEAD AAD and covered by ML-DSA-65 signatures
   over `header || nonce || ciphertext`.
3. Replay protection cache tracking `(client_id, round, key_epoch, nonce)`.
4. Ephemeral session caching with AES-256-GCM or ChaCha20-Poly1305 framing.
5. NIST FIPS 204 (ML-DSA-65) via liboqs for post-quantum client update authentication.
6. Classical ECDH (X25519) baseline for head-to-head byte/latency comparison.
"""

from dataclasses import dataclass
import hashlib
import os
import struct
import time

import oqs
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


HEADER_MAGIC = b"AQP1"
PROTOCOL_VERSION = 1
NONCE_BYTES = 12
TAG_BYTES = 16
RUN_ID_BYTES = 16
ZERO_HASH = b"\x00" * 32
MAX_CLIENT_ID_BYTES = 64


def derive_session_key(
    shared_secret: bytes,
    kem_alg: str = "ML-KEM-768",
    protocol_version: int = PROTOCOL_VERSION,
    key_epoch: int = 1,
    salt: bytes | None = None,
) -> bytes:
    """Derives a 32-byte AEAD session key from an ML-KEM shared secret using HKDF-SHA256."""
    if not shared_secret:
        raise ValueError("shared_secret must be non-empty")
    info = f"aq-pqfl|v{protocol_version}|{kem_alg}|epoch={key_epoch}".encode("ascii")
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=info,
    )
    return hkdf.derive(shared_secret)


def _make_aead(cipher_alg: str, key: bytes):
    if cipher_alg == "AES-256-GCM":
        return AESGCM(key)
    if cipher_alg == "ChaCha20-Poly1305":
        return ChaCha20Poly1305(key)
    raise ValueError(f"Unsupported AEAD cipher: {cipher_alg}")


@dataclass(frozen=True)
class PacketHeader:
    """Canonical authenticated header passed as AEAD AAD and signed with ML-DSA-65."""

    version: int
    client_id: str
    round: int
    model_hash: bytes
    key_epoch: int
    kem_ciphertext_hash: bytes

    def __post_init__(self) -> None:
        if not (0 <= self.version <= 255):
            raise ValueError(f"Invalid protocol version: {self.version}")
        cid_b = self.client_id.encode("utf-8")
        if len(cid_b) == 0 or len(cid_b) > MAX_CLIENT_ID_BYTES:
            raise ValueError(f"client_id length must be 1..{MAX_CLIENT_ID_BYTES} UTF-8 bytes")
        if not (0 <= self.round <= 0xFFFFFFFF):
            raise ValueError(f"round out of uint32 range: {self.round}")
        if len(self.model_hash) != 32:
            raise ValueError("model_hash must be exactly 32 bytes (SHA-256)")
        if not (0 <= self.key_epoch <= 0xFFFFFFFF):
            raise ValueError(f"key_epoch out of uint32 range: {self.key_epoch}")
        if len(self.kem_ciphertext_hash) != 32:
            raise ValueError("kem_ciphertext_hash must be exactly 32 bytes (SHA-256)")

    def to_bytes(self) -> bytes:
        cid_b = self.client_id.encode("utf-8")
        return (
            struct.pack("!4sBB", HEADER_MAGIC, self.version, len(cid_b))
            + cid_b
            + struct.pack("!I32sI32s", self.round, self.model_hash, self.key_epoch, self.kem_ciphertext_hash)
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> tuple["PacketHeader", int]:
        """Parses a PacketHeader prefix and returns (header, byte_length)."""
        if len(data) < 6:
            raise ValueError("Packet too short for AQ-PQFL header")
        magic, version, cid_len = struct.unpack("!4sBB", data[:6])
        if magic != HEADER_MAGIC:
            raise ValueError("Invalid AQ-PQFL packet header magic")
        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported AQ-PQFL packet version: {version}")
        if cid_len == 0 or cid_len > MAX_CLIENT_ID_BYTES:
            raise ValueError(f"Invalid header client_id length: {cid_len}")
        total_len = 6 + cid_len + 4 + 32 + 4 + 32
        if len(data) < total_len:
            raise ValueError("Truncated AQ-PQFL packet header")
        cid_bytes = data[6 : 6 + cid_len]
        try:
            client_id = cid_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Header client_id is not valid UTF-8") from exc
        rnd, model_hash, key_epoch, kem_ct_hash = struct.unpack(
            "!I32sI32s", data[6 + cid_len : total_len]
        )
        return (
            cls(
                version=version,
                client_id=client_id,
                round=rnd,
                model_hash=model_hash,
                key_epoch=key_epoch,
                kem_ciphertext_hash=kem_ct_hash,
            ),
            total_len,
        )


def split_packet(packet_bytes: bytes) -> tuple[PacketHeader, bytes, bytes, bytes]:
    """Splits `header || nonce || ciphertext` into (header, header_bytes, nonce, ciphertext)."""
    header, header_len = PacketHeader.from_bytes(packet_bytes)
    if len(packet_bytes) < header_len + NONCE_BYTES + 16:
        raise ValueError("Packet too short for nonce and AEAD authentication tag")
    header_bytes = packet_bytes[:header_len]
    nonce = packet_bytes[header_len : header_len + NONCE_BYTES]
    ciphertext = packet_bytes[header_len + NONCE_BYTES :]
    return header, header_bytes, nonce, ciphertext


class ReplayProtectionCache:
    """Tracks seen `(client_id, round, key_epoch, nonce)` tuples to reject replays."""

    def __init__(self) -> None:
        self._seen: set[tuple[str, int, int, bytes]] = set()

    def _key(self, header: PacketHeader, nonce: bytes) -> tuple[str, int, int, bytes]:
        return (header.client_id, header.round, header.key_epoch, bytes(nonce))

    def has_seen(self, header: PacketHeader, nonce: bytes) -> bool:
        return self._key(header, nonce) in self._seen

    def record(self, header: PacketHeader, nonce: bytes) -> None:
        self._seen.add(self._key(header, nonce))

    def check_and_mark(self, header: PacketHeader, nonce: bytes) -> None:
        k = self._key(header, nonce)
        if k in self._seen:
            raise ValueError(
                f"Replay detected for client={header.client_id}, round={header.round}, epoch={header.key_epoch}"
            )
        self._seen.add(k)

    def __len__(self) -> int:
        return len(self._seen)


class PQCSessionManager:
    def __init__(
        self,
        kem_alg: str = "ML-KEM-768",
        rotation_interval: int | None = 5,
        cipher_alg: str = "AES-256-GCM",
        client_id: str = "client-0",
    ):
        """
        Args:
            kem_alg: liboqs KEM algorithm name (e.g. "ML-KEM-768").
            rotation_interval: Rekey every K rounds, or None for a static session key
                (established once on the first message and reused thereafter).
            cipher_alg: AEAD cipher ("AES-256-GCM" or "ChaCha20-Poly1305").
            client_id: Default client identifier bound into authenticated packet headers.
        """
        if rotation_interval is not None and rotation_interval < 1:
            raise ValueError(f"rotation_interval must be >= 1 or None, got {rotation_interval}")
        _make_aead(cipher_alg, b"\x00" * 32)
        self.kem_alg = kem_alg
        self.rotation_interval = rotation_interval
        self.cipher_alg = cipher_alg
        self.client_id = client_id
        self.session_key: bytes | None = None
        self.key_epoch = 0
        self.kem_ct_hash = ZERO_HASH
        self.round_counter = 0
        self.message_seq = 0
        self._replay_cache = ReplayProtectionCache()

    def establish_session(self):
        """Performs full ML-KEM handshake and derives session key via HKDF-SHA256."""
        t0 = time.perf_counter()
        server_kem = oqs.KeyEncapsulation(self.kem_alg)
        client_kem = oqs.KeyEncapsulation(self.kem_alg)

        public_key = server_kem.generate_keypair()
        ciphertext, client_secret = client_kem.encap_secret(public_key)
        server_secret = server_kem.decap_secret(ciphertext)

        if client_secret != server_secret:
            raise ValueError("ML-KEM shared secret mismatch!")

        self.key_epoch += 1
        self.kem_ct_hash = hashlib.sha256(ciphertext).digest()
        self.session_key = derive_session_key(
            client_secret,
            kem_alg=self.kem_alg,
            protocol_version=PROTOCOL_VERSION,
            key_epoch=self.key_epoch,
        )
        self.round_counter = 0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        handshake_bytes = len(public_key) + len(ciphertext)
        return {
            "handshake_bytes": handshake_bytes,
            "public_key_bytes": len(public_key),
            "ciphertext_bytes": len(ciphertext),
            "kem_ciphertext_hash": self.kem_ct_hash,
            "key_epoch": self.key_epoch,
            "handshake_ms": elapsed_ms,
        }

    def encrypt_payload(
        self,
        payload: bytes,
        force_rekey: bool = False,
        *,
        client_id: str | None = None,
        round_num: int | None = None,
        model_hash: bytes | None = None,
    ):
        """
        Encrypts payload with AEAD using the HKDF-derived session key and binds
        `PacketHeader` as AAD. Returns `packet_bytes = header || nonce || ciphertext`.
        """
        handshake_overhead = 0
        handshake_ms = 0.0
        did_rekey = False

        should_rotate = (
            self.rotation_interval is not None
            and (self.round_counter % self.rotation_interval == 0)
        )
        if self.session_key is None or force_rekey or should_rotate:
            hs = self.establish_session()
            handshake_overhead = hs["handshake_bytes"]
            handshake_ms = hs["handshake_ms"]
            did_rekey = True

        self.message_seq += 1
        header = PacketHeader(
            version=PROTOCOL_VERSION,
            client_id=client_id if client_id is not None else self.client_id,
            round=self.message_seq if round_num is None else round_num,
            model_hash=ZERO_HASH if model_hash is None else model_hash,
            key_epoch=self.key_epoch,
            kem_ciphertext_hash=self.kem_ct_hash,
        )
        header_bytes = header.to_bytes()

        t0 = time.perf_counter()
        nonce = os.urandom(NONCE_BYTES)
        aead = _make_aead(self.cipher_alg, self.session_key)
        ciphertext = aead.encrypt(nonce, payload, header_bytes)
        encrypted_blob = header_bytes + nonce + ciphertext
        enc_ms = (time.perf_counter() - t0) * 1000.0
        framing_bytes = len(encrypted_blob) - len(payload)  # header + 12B nonce + 16B tag

        self.round_counter += 1
        return {
            "packet_bytes": encrypted_blob,
            "header": header,
            "header_bytes": header_bytes,
            "nonce": nonce,
            "ciphertext": ciphertext,
            "key_epoch": self.key_epoch,
            "kem_ciphertext_hash": self.kem_ct_hash,
            "total_wire_bytes": len(encrypted_blob) + handshake_overhead,
            "handshake_bytes": handshake_overhead,
            "framing_bytes": framing_bytes,
            "payload_bytes": len(encrypted_blob),
            "did_rekey": did_rekey,
            "handshake_ms": handshake_ms,
            "crypto_ms": handshake_ms + enc_ms,
        }

    def decrypt_payload(
        self,
        encrypted_blob: bytes,
        *,
        expected_client_id: str | None = None,
        expected_round: int | None = None,
        expected_model_hash: bytes | None = None,
        expected_key_epoch: int | None = None,
        expected_kem_ct_hash: bytes | None = None,
        replay_cache: ReplayProtectionCache | None = None,
    ) -> bytes:
        """
        Verifies header bindings, rejects replays, and decrypts `header || nonce || ciphertext`
        using `header` as AEAD AAD. Raises ValueError on replay, tampering, or header mismatch.
        """
        if self.session_key is None:
            raise ValueError("No active session key established")

        header, header_bytes, nonce, ciphertext = split_packet(encrypted_blob)

        if expected_client_id is not None and header.client_id != expected_client_id:
            raise ValueError(f"Header client_id mismatch: {header.client_id} != {expected_client_id}")
        if expected_round is not None and header.round != expected_round:
            raise ValueError(f"Header round mismatch: {header.round} != {expected_round}")
        if expected_model_hash is not None and header.model_hash != expected_model_hash:
            raise ValueError("Header model_hash mismatch")
        if expected_key_epoch is not None and header.key_epoch != expected_key_epoch:
            raise ValueError(f"Header key_epoch mismatch: {header.key_epoch} != {expected_key_epoch}")
        if expected_kem_ct_hash is not None and header.kem_ciphertext_hash != expected_kem_ct_hash:
            raise ValueError("Header kem_ciphertext_hash mismatch")

        cache = replay_cache if replay_cache is not None else self._replay_cache
        if cache.has_seen(header, nonce):
            raise ValueError(
                f"Replay detected for client={header.client_id}, round={header.round}, epoch={header.key_epoch}"
            )

        aead = _make_aead(self.cipher_alg, self.session_key)
        try:
            plaintext = aead.decrypt(nonce, ciphertext, header_bytes)
        except InvalidTag as exc:
            raise ValueError("AEAD authentication failed (header, nonce, or ciphertext tampered)") from exc

        # Record only after authentication succeeds so invalid packets cannot poison the cache.
        cache.record(header, nonce)
        return plaintext


class MLDSASigner:
    """NIST FIPS 204 (ML-DSA-65) post-quantum signature wrapper using liboqs."""

    def __init__(self, sig_alg: str = "ML-DSA-65"):
        self.sig_alg = sig_alg
        self._signer = oqs.Signature(self.sig_alg)
        self.public_key = self._signer.generate_keypair()

    def sign(self, message: bytes) -> tuple[bytes, float]:
        """Returns (signature_bytes, sign_latency_ms)."""
        t0 = time.perf_counter()
        signature = self._signer.sign(message)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return signature, elapsed_ms

    def sign_packet(self, header_bytes: bytes, nonce: bytes, ciphertext: bytes) -> tuple[bytes, float]:
        """Signs canonical `header || nonce || ciphertext`."""
        return self.sign(header_bytes + nonce + ciphertext)

    @staticmethod
    def verify(
        message: bytes,
        signature: bytes,
        public_key: bytes,
        sig_alg: str = "ML-DSA-65",
    ) -> tuple[bool, float]:
        """Returns (is_valid, verify_latency_ms)."""
        t0 = time.perf_counter()
        verifier = oqs.Signature(sig_alg)
        try:
            valid = bool(verifier.verify(message, signature, public_key))
        except Exception:
            valid = False
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return valid, elapsed_ms

    @staticmethod
    def verify_packet(
        header_bytes: bytes,
        nonce: bytes,
        ciphertext: bytes,
        signature: bytes,
        public_key: bytes,
        sig_alg: str = "ML-DSA-65",
    ) -> tuple[bool, float]:
        """Verifies canonical `header || nonce || ciphertext`."""
        return MLDSASigner.verify(header_bytes + nonce + ciphertext, signature, public_key, sig_alg)

    def sign_server_kem_pk(
        self,
        server_round: int,
        key_epoch: int,
        target_id: str,
        server_kem_pk: bytes,
        *,
        run_id: bytes,
    ) -> tuple[bytes, float]:
        """Signs a server ML-KEM-768 public key bound to run, round, epoch, and target client."""
        msg = build_server_kem_message(server_round, key_epoch, target_id, server_kem_pk, run_id=run_id)
        return self.sign(msg)

    @staticmethod
    def verify_server_kem_pk(
        server_round: int,
        key_epoch: int,
        target_id: str,
        server_kem_pk: bytes,
        signature: bytes,
        server_public_key: bytes,
        sig_alg: str = "ML-DSA-65",
        *,
        run_id: bytes,
    ) -> tuple[bool, float]:
        """Verifies a server-signed ML-KEM-768 public key."""
        msg = build_server_kem_message(server_round, key_epoch, target_id, server_kem_pk, run_id=run_id)
        return MLDSASigner.verify(msg, signature, server_public_key, sig_alg)

    def sign_server_model(
        self,
        server_round: int,
        key_epoch: int,
        model_hash: bytes,
        *,
        run_id: bytes,
    ) -> tuple[bytes, float]:
        """Signs a broadcast global model SHA-256 hash bound to run, round, and key epoch."""
        msg = build_server_model_message(server_round, key_epoch, model_hash, run_id=run_id)
        return self.sign(msg)

    @staticmethod
    def verify_server_model(
        server_round: int,
        key_epoch: int,
        model_hash: bytes,
        signature: bytes,
        server_public_key: bytes,
        sig_alg: str = "ML-DSA-65",
        *,
        run_id: bytes,
    ) -> tuple[bool, float]:
        """Verifies a server-signed global model hash."""
        msg = build_server_model_message(server_round, key_epoch, model_hash, run_id=run_id)
        return MLDSASigner.verify(msg, signature, server_public_key, sig_alg)


def _check_run_id(run_id: bytes) -> bytes:
    if len(run_id) != RUN_ID_BYTES:
        raise ValueError(f"run_id must be exactly {RUN_ID_BYTES} bytes")
    return run_id


def build_server_kem_message(
    server_round: int,
    key_epoch: int,
    target_id: str,
    server_kem_pk: bytes,
    *,
    run_id: bytes,
) -> bytes:
    """Domain-separated canonical message for server ML-KEM public key authentication."""
    tid_b = target_id.encode("utf-8")
    return (
        b"AQSRV-KEM|v2|"
        + _check_run_id(run_id)
        + struct.pack("!IIH", server_round, key_epoch, len(tid_b))
        + tid_b
        + struct.pack("!H", len(server_kem_pk))
        + server_kem_pk
    )


def build_server_model_message(
    server_round: int,
    key_epoch: int,
    model_hash: bytes,
    *,
    run_id: bytes,
) -> bytes:
    """Domain-separated canonical message for server broadcast model authentication."""
    if len(model_hash) != 32:
        raise ValueError("model_hash must be exactly 32 bytes (SHA-256)")
    return b"AQSRV-MDL|v2|" + _check_run_id(run_id) + struct.pack("!II", server_round, key_epoch) + model_hash


class ClassicalECDHManager:
    """Classical X25519 + AES-256-GCM baseline (vulnerable to Shor's algorithm / HNDL)."""

    def __init__(self):
        self.session_key = None

    def encrypt_payload(self, payload: bytes):
        t0 = time.perf_counter()
        server_priv = x25519.X25519PrivateKey.generate()
        client_priv = x25519.X25519PrivateKey.generate()

        server_pub = server_priv.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        client_pub = client_priv.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )

        shared = client_priv.exchange(server_priv.public_key())
        key = HKDF(
            algorithm=hashes.SHA256(), length=32, salt=None, info=b"ecdh-fl"
        ).derive(shared)
        self.session_key = key

        nonce = os.urandom(NONCE_BYTES)
        encrypted_blob = nonce + AESGCM(key).encrypt(nonce, payload, None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        handshake_bytes = len(server_pub) + len(client_pub)  # 64 bytes total
        return {
            "packet_bytes": encrypted_blob,
            "total_wire_bytes": len(encrypted_blob) + handshake_bytes,
            "handshake_bytes": handshake_bytes,
            "framing_bytes": len(encrypted_blob) - len(payload),
            "payload_bytes": len(encrypted_blob),
            "crypto_ms": elapsed_ms,
        }
