"""
Post-Quantum & Classical Cryptographic Layer for AQ-PQFL.
Implements:
1. NIST FIPS 203 (ML-KEM-768) key exchange via liboqs with HKDF-SHA256 key derivation.
2. Explicit authenticated packet header (`version`, `client_id`, `round`, `model_hash`,
   `key_epoch`, `kem_ciphertext_hash`) bound as AEAD AAD and covered by ML-DSA-65 signatures
   over `header || nonce || ciphertext`.
3. Replay protection cache tracking `(client_id, round, key_epoch, nonce)`.
4. NIST FIPS 204 (ML-DSA-65) signatures via liboqs for updates and server broadcasts.
5. Classical X25519 and Ed25519 behind the same interfaces, as the comparison baseline.

The protocol itself, including session handling and encryption, is in `fl_protocol.py`.
"""

from dataclasses import dataclass
import hashlib
import struct
import time

import oqs
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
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

    def __len__(self) -> int:
        return len(self._seen)


class KEMServer:
    """
    Server end of one key exchange. X25519 is wrapped as a KEM, where the "ciphertext"
    is the client's ephemeral public key, so both suites share one protocol.
    """

    def __init__(self, kem_alg: str = "ML-KEM-768"):
        self.kem_alg = kem_alg
        if kem_alg == "X25519":
            self._private = x25519.X25519PrivateKey.generate()
            self.public_key = self._private.public_key().public_bytes_raw()
        else:
            self._kem = oqs.KeyEncapsulation(kem_alg)
            self.public_key = self._kem.generate_keypair()

    def decapsulate(self, ciphertext: bytes) -> bytes:
        if self.kem_alg != "X25519":
            return self._kem.decap_secret(ciphertext)
        shared = self._private.exchange(x25519.X25519PublicKey.from_public_bytes(ciphertext))
        return _bind_x25519(shared, ciphertext, self.public_key)


def kem_encapsulate(kem_alg: str, public_key: bytes) -> tuple[bytes, bytes]:
    """Client end of one key exchange. Returns (ciphertext, shared_secret)."""
    if kem_alg != "X25519":
        return oqs.KeyEncapsulation(kem_alg).encap_secret(public_key)
    private = x25519.X25519PrivateKey.generate()
    ciphertext = private.public_key().public_bytes_raw()
    shared = private.exchange(x25519.X25519PublicKey.from_public_bytes(public_key))
    return ciphertext, _bind_x25519(shared, ciphertext, public_key)


def _bind_x25519(shared: bytes, client_public: bytes, server_public: bytes) -> bytes:
    """Raw X25519 output does not commit to the public keys, so hash them in (as in DHKEM)."""
    return hashlib.sha256(b"AQPQFL-X25519|v1|" + shared + client_public + server_public).digest()


class Signer:
    """`ML-DSA-65` (NIST FIPS 204, via liboqs) or classical `Ed25519` signatures."""

    def __init__(self, sig_alg: str = "ML-DSA-65", secret_key: bytes | None = None):
        """Generates a key pair, or signs with an existing `secret_key` (`public_key` is then None)."""
        self.sig_alg = sig_alg
        self.public_key: bytes | None = None
        if sig_alg == "Ed25519":
            if secret_key is None:
                self._signer = ed25519.Ed25519PrivateKey.generate()
                self.public_key = self._signer.public_key().public_bytes_raw()
            else:
                self._signer = ed25519.Ed25519PrivateKey.from_private_bytes(secret_key)
        else:
            self._signer = oqs.Signature(sig_alg, secret_key=secret_key)
            if secret_key is None:
                self.public_key = self._signer.generate_keypair()

    def export_secret_key(self) -> bytes:
        if self.sig_alg == "Ed25519":
            return self._signer.private_bytes_raw()
        return self._signer.export_secret_key()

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
        try:
            if sig_alg == "Ed25519":
                ed25519.Ed25519PublicKey.from_public_bytes(public_key).verify(signature, message)
                valid = True
            else:
                valid = bool(oqs.Signature(sig_alg).verify(message, signature, public_key))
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
        return Signer.verify(header_bytes + nonce + ciphertext, signature, public_key, sig_alg)

    def sign_server_kem_pk(
        self,
        server_round: int,
        key_epoch: int,
        target_id: str,
        server_kem_pk: bytes,
        *,
        run_id: bytes,
    ) -> tuple[bytes, float]:
        """Signs a server key-exchange public key bound to run, round, epoch, and target client."""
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
        """Verifies a server-signed key-exchange public key."""
        msg = build_server_kem_message(server_round, key_epoch, target_id, server_kem_pk, run_id=run_id)
        return Signer.verify(msg, signature, server_public_key, sig_alg)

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
        return Signer.verify(msg, signature, server_public_key, sig_alg)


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
