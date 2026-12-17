"""
Post-Quantum & Classical Cryptographic Layer for AQ-PQFL.
Implements:
1. NIST FIPS 203 (ML-KEM-512 / ML-KEM-768) via liboqs for quantum-safe key exchange.
2. Ephemeral Session Caching with AES-256-GCM symmetric framing and periodic key rotation.
3. Classical ECDH (X25519) baseline for head-to-head byte/latency comparison.
"""

import os
import time
import oqs
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives import serialization


class PQCSessionManager:
    def __init__(self, kem_alg: str = "ML-KEM-768", rotation_interval: int = 5):
        self.kem_alg = kem_alg
        self.rotation_interval = rotation_interval
        self.session_key = None
        self.round_counter = 0

    def establish_session(self):
        """Performs full ML-KEM encapsulation handshake and returns handshake byte overhead & time."""
        t0 = time.perf_counter()
        server_kem = oqs.KeyEncapsulation(self.kem_alg)
        client_kem = oqs.KeyEncapsulation(self.kem_alg)

        public_key = server_kem.generate_keypair()
        ciphertext, client_secret = client_kem.encap_secret(public_key)
        server_secret = server_kem.decap_secret(ciphertext)

        assert client_secret == server_secret, "ML-KEM shared secret mismatch!"
        self.session_key = client_secret[:32]
        self.round_counter = 0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        handshake_bytes = len(public_key) + len(ciphertext)
        return {
            "handshake_bytes": handshake_bytes,
            "public_key_bytes": len(public_key),
            "ciphertext_bytes": len(ciphertext),
            "handshake_ms": elapsed_ms,
        }

    def encrypt_payload(self, payload: bytes, force_rekey: bool = False):
        """
        Encrypts payload using cached AES-256-GCM session key.
        Re-runs ML-KEM only when session is uninitialized, expired, or force_rekey=True.
        """
        handshake_overhead = 0
        handshake_ms = 0.0

        if (
            self.session_key is None
            or force_rekey
            or (self.round_counter % self.rotation_interval == 0)
        ):
            hs = self.establish_session()
            handshake_overhead = hs["handshake_bytes"]
            handshake_ms = hs["handshake_ms"]

        t0 = time.perf_counter()
        nonce = os.urandom(12)
        aesgcm = AESGCM(self.session_key)
        encrypted_blob = nonce + aesgcm.encrypt(nonce, payload, None)
        enc_ms = (time.perf_counter() - t0) * 1000.0

        self.round_counter += 1
        return {
            "packet_bytes": encrypted_blob,
            "total_wire_bytes": len(encrypted_blob) + handshake_overhead,
            "handshake_bytes": handshake_overhead,
            "payload_bytes": len(encrypted_blob),
            "crypto_ms": handshake_ms + enc_ms,
        }

    def decrypt_payload(self, encrypted_blob: bytes) -> bytes:
        nonce = encrypted_blob[:12]
        ciphertext = encrypted_blob[12:]
        aesgcm = AESGCM(self.session_key)
        return aesgcm.decrypt(nonce, ciphertext, None)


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

        nonce = os.urandom(12)
        encrypted_blob = nonce + AESGCM(key).encrypt(nonce, payload, None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        handshake_bytes = len(server_pub) + len(client_pub)  # 64 bytes total
        return {
            "packet_bytes": encrypted_blob,
            "total_wire_bytes": len(encrypted_blob) + handshake_bytes,
            "handshake_bytes": handshake_bytes,
            "payload_bytes": len(encrypted_blob),
            "crypto_ms": elapsed_ms,
        }
