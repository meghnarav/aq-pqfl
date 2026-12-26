"""
Security regression test suite verifying all three P0 audit fixes:
  1. Strict non-pickle binary gradient format & bounds checking (`compression.py`).
  2. HKDF-SHA256 derivation, explicit authenticated header AAD, ML-DSA-65 signature
     over `header || nonce || ciphertext`, and replay protection (`pqc_crypto.py`).
  3. Hardened Flower server verification: trusted public-key registry, derived `cid`,
     uniform weights immune to inflated `num_examples`, safe empty rounds, and no
     plaintext keys written to disk (`run_flower_sim.py`).
"""

import ast
import hashlib
import os
import pickle
import struct
import unittest
import zlib
from pathlib import Path

import numpy as np
import oqs
import torch
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from flwr.common import RecordDict

import compression
import pqc_crypto
import run_flower_sim


REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_ID = b"\x07" * 16


def _sample_delta() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        "layer1.weight": torch.randn(8, 6, dtype=torch.float32),
        "layer1.bias": torch.randn(8, dtype=torch.float32),
    }


def _build_raw_binary_layer(
    name: str,
    shape: tuple[int, ...],
    flags: int,
    scale: float,
    nnz: int,
    idx_bytes: bytes,
    val_bytes: bytes,
    magic: bytes = compression.MAGIC_COMPRESSED,
    version: int = compression.FORMAT_VERSION,
) -> bytes:
    name_b = name.encode("utf-8")
    body = (
        struct.pack("!4sBH", magic, version, 1)
        + struct.pack("!H", len(name_b))
        + name_b
        + struct.pack("!BB", flags, len(shape))
        + struct.pack(f"!{len(shape)}I", *shape)
        + struct.pack("!fI", float(scale), nnz)
        + idx_bytes
        + val_bytes
    )
    return zlib.compress(body) if magic == compression.MAGIC_COMPRESSED else body


class _EvilPickle:
    executed = False

    def __reduce__(self):
        # Attempt to flip the class flag during unpickling.
        return (_mark_executed, ())


def _mark_executed():
    _EvilPickle.executed = True
    return "pwned"


class TestCompressionSecurity(unittest.TestCase):
    def test_no_pickle_import_in_compression(self):
        src = (REPO_ROOT / "compression.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "pickle")
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "pickle")

    def test_valid_round_trips(self):
        delta = _sample_delta()
        shapes = {k: tuple(v.shape) for k, v in delta.items()}

        # Top-K + INT8
        c_blob = compression.compress_gradients(delta, top_k_ratio=0.25, quantize_int8=True)
        out = compression.decompress_gradients(c_blob, expected_shapes=shapes)
        self.assertEqual(set(out.keys()), set(delta.keys()))
        for k in delta:
            self.assertEqual(tuple(out[k].shape), shapes[k])
            self.assertTrue(torch.all(torch.isfinite(out[k])))

        # Raw Float32
        r_blob = compression.serialize_raw_gradients(delta)
        out_raw = compression.decompress_gradients(r_blob, expected_shapes=shapes)
        for k in delta:
            torch.testing.assert_close(out_raw[k], delta[k])

    def test_crafted_pickle_rejected_without_execution(self):
        _EvilPickle.executed = False
        raw_evil = pickle.dumps(_EvilPickle())
        with self.assertRaises(ValueError):
            compression.decompress_gradients(raw_evil)
        self.assertFalse(_EvilPickle.executed)

        zlib_evil = zlib.compress(raw_evil)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(zlib_evil)
        self.assertFalse(_EvilPickle.executed)

    def test_oversized_compressed_and_zip_bomb_rejected(self):
        small_blob = compression.compress_gradients(_sample_delta(), top_k_ratio=0.2, quantize_int8=True)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(small_blob, max_compressed_bytes=len(small_blob) - 1)

        bomb = zlib.compress(b"\x00" * (2 * 1024 * 1024), level=9)
        self.assertLess(len(bomb), 10_000)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(bomb, max_decompressed_bytes=64 * 1024)

    def test_out_of_bounds_and_duplicate_indices_rejected(self):
        oob_idx = np.array([0, 12], dtype="<u2").tobytes()  # numel=10 -> index 12 is OOB
        vals = np.array([1, 2], dtype="<i1").tobytes()
        flags = compression.FLAG_QUANTIZED | compression.FLAG_SPARSE | compression.FLAG_IDX_UINT16
        blob_oob = _build_raw_binary_layer("w", (10,), flags, 0.1, 2, oob_idx, vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_oob)

        dup_idx = np.array([3, 3], dtype="<u2").tobytes()
        blob_dup = _build_raw_binary_layer("w", (10,), flags, 0.1, 2, dup_idx, vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_dup)

    def test_non_finite_values_and_bad_scale_rejected(self):
        nan_vals = np.array([0.0, float("nan"), 1.0, 2.0], dtype="<f4").tobytes()
        blob_nan = _build_raw_binary_layer("w", (4,), 0, 1.0, 4, b"", nan_vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_nan)

        inf_vals = np.array([0.0, float("inf"), 1.0, 2.0], dtype="<f4").tobytes()
        blob_inf = _build_raw_binary_layer("w", (4,), 0, 1.0, 4, b"", inf_vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_inf)

        q_vals = np.array([1, 2, 3, 4], dtype="<i1").tobytes()
        blob_bad_scale = _build_raw_binary_layer("w", (4,), compression.FLAG_QUANTIZED, float("nan"), 4, b"", q_vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_bad_scale)

    def test_shape_mismatch_and_trailing_bytes_rejected(self):
        delta = _sample_delta()
        blob = compression.compress_gradients(delta, top_k_ratio=0.5, quantize_int8=True)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob, expected_shapes={"layer1.weight": (2, 2), "layer1.bias": (8,)})

        raw = zlib.decompress(blob) + b"\xde\xad"
        with self.assertRaises(ValueError):
            compression.decompress_gradients(zlib.compress(raw))

    def test_varint_delta_malformed_inputs_rejected(self):
        flags = compression.FLAG_QUANTIZED | compression.FLAG_SPARSE | compression.FLAG_IDX_DELTA_VARINT
        vals = np.array([1, 2], dtype="<i1").tobytes()

        # Duplicate index via zero delta on second entry: [3, 0] -> indices [3, 3]
        blob_dup = _build_raw_binary_layer("w", (10,), flags, 0.1, 2, bytes([3, 0]), vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_dup)

        # Out-of-bounds cumulative index: [6, 5] -> indices [6, 11] >= numel=10
        blob_oob = _build_raw_binary_layer("w", (10,), flags, 0.1, 2, bytes([6, 5]), vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_oob)

        # Overflow / unterminated varint (> 35 shift bits)
        blob_ovf = _build_raw_binary_layer("w", (10,), flags, 0.1, 2, bytes([0x80] * 8 + [0x01]), vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_ovf)

        # Conflicting index flags (varint + uint16)
        blob_conflict = _build_raw_binary_layer("w", (10,), flags | compression.FLAG_IDX_UINT16, 0.1, 2, bytes([1, 1]), vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_conflict)

    def test_byte_ledger_exact_conservation(self):
        import accounting

        ledger = accounting.ByteLedger()
        e1 = ledger.add(
            uplink_payload_bytes=11_480,
            downlink_model_bytes=192_550,
            kem_handshake_bytes=2_272,
            dsa_signature_bytes=3_309,
            aead_framing_bytes=114,
        )
        self.assertEqual(e1["total_wire_bytes"], 209_725)
        self.assertEqual(
            ledger.total_wire_bytes,
            sum(ledger.as_bytes_dict()[k] for k in accounting.COMPONENT_KEYS),
        )
        with self.assertRaises(ValueError):
            accounting.account_round_bytes(uplink_payload_bytes=-1)


class TestCryptoSecurity(unittest.TestCase):
    def test_hkdf_derivation_properties(self):
        secret = b"\x11" * 32
        k1 = pqc_crypto.derive_session_key(secret, kem_alg="ML-KEM-768", protocol_version=1, key_epoch=1)
        k2 = pqc_crypto.derive_session_key(secret, kem_alg="ML-KEM-768", protocol_version=1, key_epoch=2)
        k1_again = pqc_crypto.derive_session_key(secret, kem_alg="ML-KEM-768", protocol_version=1, key_epoch=1)
        self.assertEqual(len(k1), 32)
        self.assertEqual(k1, k1_again)
        self.assertNotEqual(k1, secret)
        self.assertNotEqual(k1, k2)

    def test_round_trip_both_aead_ciphers(self):
        model_hash = hashlib.sha256(b"model-v1").digest()
        for cipher in ("AES-256-GCM", "ChaCha20-Poly1305"):
            mgr = pqc_crypto.PQCSessionManager(kem_alg="ML-KEM-768", cipher_alg=cipher, client_id="client-7")
            res = mgr.encrypt_payload(b"secret-gradient", round_num=3, model_hash=model_hash)
            self.assertEqual(res["packet_bytes"], res["header_bytes"] + res["nonce"] + res["ciphertext"])
            plain = mgr.decrypt_payload(
                res["packet_bytes"],
                expected_client_id="client-7",
                expected_round=3,
                expected_model_hash=model_hash,
                expected_key_epoch=res["key_epoch"],
                expected_kem_ct_hash=res["kem_ciphertext_hash"],
            )
            self.assertEqual(plain, b"secret-gradient")

    def test_replay_rejected_and_tampered_packet_does_not_poison_cache(self):
        mgr = pqc_crypto.PQCSessionManager(kem_alg="ML-KEM-768", client_id="client-0")
        model_hash = hashlib.sha256(b"m").digest()
        res = mgr.encrypt_payload(b"update-1", round_num=1, model_hash=model_hash)
        pkt = res["packet_bytes"]

        # Flip last byte of ciphertext -> fails AEAD authentication.
        tampered = pkt[:-1] + bytes([pkt[-1] ^ 0x01])
        with self.assertRaises(ValueError):
            mgr.decrypt_payload(tampered)

        # Original valid packet MUST still succeed once (cache wasn't poisoned).
        self.assertEqual(mgr.decrypt_payload(pkt), b"update-1")

        # Replaying the exact same valid packet MUST be rejected.
        with self.assertRaises(ValueError):
            mgr.decrypt_payload(pkt)

    def test_header_field_flipping_fails_aead_and_mldsa_signature(self):
        mgr = pqc_crypto.PQCSessionManager(kem_alg="ML-KEM-768", client_id="client-2")
        signer = pqc_crypto.MLDSASigner("ML-DSA-65")
        model_hash = hashlib.sha256(b"global-model").digest()
        res = mgr.encrypt_payload(b"payload-xyz", round_num=4, model_hash=model_hash)
        sig, _ = signer.sign_packet(res["header_bytes"], res["nonce"], res["ciphertext"])

        ok, _ = pqc_crypto.MLDSASigner.verify_packet(
            res["header_bytes"], res["nonce"], res["ciphertext"], sig, signer.public_key
        )
        self.assertTrue(ok)

        orig_hdr = res["header"]
        tampered_headers = [
            pqc_crypto.PacketHeader(
                orig_hdr.version, orig_hdr.client_id, orig_hdr.round + 1,
                orig_hdr.model_hash, orig_hdr.key_epoch, orig_hdr.kem_ciphertext_hash,
            ),
            pqc_crypto.PacketHeader(
                orig_hdr.version, "client-9", orig_hdr.round,
                orig_hdr.model_hash, orig_hdr.key_epoch, orig_hdr.kem_ciphertext_hash,
            ),
            pqc_crypto.PacketHeader(
                orig_hdr.version, orig_hdr.client_id, orig_hdr.round,
                hashlib.sha256(b"other-model").digest(), orig_hdr.key_epoch, orig_hdr.kem_ciphertext_hash,
            ),
            pqc_crypto.PacketHeader(
                orig_hdr.version, orig_hdr.client_id, orig_hdr.round,
                orig_hdr.model_hash, orig_hdr.key_epoch + 1, orig_hdr.kem_ciphertext_hash,
            ),
        ]

        for bad_hdr in tampered_headers:
            bad_hb = bad_hdr.to_bytes()
            bad_pkt = bad_hb + res["nonce"] + res["ciphertext"]
            with self.assertRaises(ValueError):
                mgr.decrypt_payload(bad_pkt)
            bad_ok, _ = pqc_crypto.MLDSASigner.verify_packet(
                bad_hb, res["nonce"], res["ciphertext"], sig, signer.public_key
            )
            self.assertFalse(bad_ok)

        # Flipping nonce also fails AEAD and signature verification.
        bad_nonce = bytes([res["nonce"][0] ^ 0xFF]) + res["nonce"][1:]
        with self.assertRaises(ValueError):
            mgr.decrypt_payload(res["header_bytes"] + bad_nonce + res["ciphertext"])
        bad_ok, _ = pqc_crypto.MLDSASigner.verify_packet(
            res["header_bytes"], bad_nonce, res["ciphertext"], sig, signer.public_key
        )
        self.assertFalse(bad_ok)


class TestFlowerSecurity(unittest.TestCase):
    def _make_signed_submission(
        self,
        *,
        proxy_cid: str,
        header_cid: str,
        sk_bytes: bytes,
        delta: dict[str, torch.Tensor],
        server_round: int,
        key_epoch: int,
        model_hash: bytes,
        server_pk: bytes,
        claimed_cid_meta=None,
        num_examples: int = 100,
    ) -> dict:
        compressed = compression.compress_gradients(delta, top_k_ratio=1.0, quantize_int8=True)
        client_kem = oqs.KeyEncapsulation(run_flower_sim.KEM_ALG)
        kem_ct, shared = client_kem.encap_secret(server_pk)
        kem_ct_hash = hashlib.sha256(kem_ct).digest()
        sess_key = pqc_crypto.derive_session_key(
            shared, kem_alg=run_flower_sim.KEM_ALG, protocol_version=1, key_epoch=key_epoch
        )
        hdr = pqc_crypto.PacketHeader(
            version=1,
            client_id=header_cid,
            round=server_round,
            model_hash=model_hash,
            key_epoch=key_epoch,
            kem_ciphertext_hash=kem_ct_hash,
        )
        hb = hdr.to_bytes()
        nonce = os.urandom(12)
        ct = AESGCM(sess_key).encrypt(nonce, compressed, hb)
        blob = hb + nonce + ct
        signer = oqs.Signature(run_flower_sim.SIG_ALG, secret_key=sk_bytes)
        sig = signer.sign(blob)
        sub = {
            "proxy_cid": proxy_cid,
            "packet": blob,
            "signature": sig,
            "kem_ct": kem_ct,
            "num_examples": num_examples,
        }
        if claimed_cid_meta is not None:
            sub["cid"] = claimed_cid_meta
        return sub

    def test_forged_cid_rejected_and_inflated_num_examples_ignored(self):
        registry, client_sks = run_flower_sim.provision_client_identities(2)
        rogue = oqs.Signature(run_flower_sim.SIG_ALG)
        _ = rogue.generate_keypair()
        rogue_sk = rogue.export_secret_key()

        model_hash = hashlib.sha256(b"round-1-model").digest()
        d0 = {"w": torch.full((4, 4), 1.0, dtype=torch.float32)}
        d1 = {"w": torch.full((4, 4), 3.0, dtype=torch.float32)}
        d_evil = {"w": torch.full((4, 4), -999.0, dtype=torch.float32)}
        shapes = {"w": (4, 4)}

        kem_servers = {}
        pks = {}
        for p in ("p0", "p1", "p_rogue"):
            k = oqs.KeyEncapsulation(run_flower_sim.KEM_ALG)
            pks[p] = k.generate_keypair()
            kem_servers[p] = k

        # client-0 inflates num_examples to 10**9; client-1 spoofs metadata cid=0 while signing as client-1;
        # rogue attempts to impersonate client-0 with an unregistered ML-DSA-65 key.
        subs = [
            self._make_signed_submission(
                proxy_cid="p0", header_cid="client-0", sk_bytes=client_sks[0],
                delta=d0, server_round=1, key_epoch=1, model_hash=model_hash,
                server_pk=pks["p0"], claimed_cid_meta=0, num_examples=10**9,
            ),
            self._make_signed_submission(
                proxy_cid="p1", header_cid="client-1", sk_bytes=client_sks[1],
                delta=d1, server_round=1, key_epoch=1, model_hash=model_hash,
                server_pk=pks["p1"], claimed_cid_meta=0, num_examples=10,
            ),
            self._make_signed_submission(
                proxy_cid="p_rogue", header_cid="client-0", sk_bytes=rogue_sk,
                delta=d_evil, server_round=1, key_epoch=1, model_hash=model_hash,
                server_pk=pks["p_rogue"], claimed_cid_meta=0, num_examples=10**9,
            ),
        ]

        replay_cache = pqc_crypto.ReplayProtectionCache()
        deltas, weights, stats = run_flower_sim.verify_and_aggregate_round(
            server_round=1,
            expected_model_hash=model_hash,
            expected_key_epoch=1,
            submissions=subs,
            trusted_registry=registry,
            kem_servers=kem_servers,
            session_keys={},
            replay_cache=replay_cache,
            expected_shapes=shapes,
            max_update_norm=20.0,
        )

        self.assertEqual(stats["verified"], 2)
        self.assertEqual(stats["rejected"], 1)
        # Identity strictly came from verified signature registry entry, ignoring forged metadata cid=0.
        self.assertEqual(stats["verified_cids"], ["client-0", "client-1"])
        # Uniform weights: inflated num_examples=10**9 has zero effect.
        self.assertEqual(weights, [0.5, 0.5])
        agg = sum(w * d["w"] for w, d in zip(weights, deltas))
        self.assertTrue(torch.allclose(agg, torch.full((4, 4), 2.0), atol=0.05))

        # Replaying the exact same valid packet must be rejected.
        d_rep, w_rep, s_rep = run_flower_sim.verify_and_aggregate_round(
            server_round=1,
            expected_model_hash=model_hash,
            expected_key_epoch=1,
            submissions=[subs[0]],
            trusted_registry=registry,
            kem_servers=kem_servers,
            session_keys={},
            replay_cache=replay_cache,
            expected_shapes=shapes,
        )
        self.assertEqual(d_rep, [])
        self.assertEqual(w_rep, [])
        self.assertEqual(s_rep["verified"], 0)
        self.assertEqual(s_rep["rejected"], 1)

    def test_zero_valid_updates_and_stale_model_hash_handled_safely(self):
        registry, client_sks = run_flower_sim.provision_client_identities(1)
        k = oqs.KeyEncapsulation(run_flower_sim.KEM_ALG)
        pk = k.generate_keypair()

        stale_hash = hashlib.sha256(b"old-model").digest()
        cur_hash = hashlib.sha256(b"new-model").digest()
        sub = self._make_signed_submission(
            proxy_cid="p0", header_cid="client-0", sk_bytes=client_sks[0],
            delta={"w": torch.ones(2, 2)}, server_round=2, key_epoch=1,
            model_hash=stale_hash, server_pk=pk,
        )

        deltas, weights, stats = run_flower_sim.verify_and_aggregate_round(
            server_round=2,
            expected_model_hash=cur_hash,
            expected_key_epoch=1,
            submissions=[sub],
            trusted_registry=registry,
            kem_servers={"p0": k},
            session_keys={},
            replay_cache=pqc_crypto.ReplayProtectionCache(),
            expected_shapes={"w": (2, 2)},
        )
        self.assertEqual(deltas, [])
        self.assertEqual(weights, [])
        self.assertEqual(stats["verified"], 0)
        self.assertEqual(stats["rejected"], 1)

    def test_no_key_files_written_in_flower_sim(self):
        src = (REPO_ROOT / "run_flower_sim.py").read_text(encoding="utf-8")
        for forbidden in ("mldsa.sk", "mldsa.pk", "session.key", "TemporaryDirectory"):
            self.assertNotIn(forbidden, src)
        self.assertFalse(hasattr(run_flower_sim, "_WORKER_SESSIONS"))

    def test_extreme_1e30_update_clipped_without_overflow_or_destruction(self):
        # Raw Float32 1e30 squared overflows float32 -> inf; clip_update_l2 uses float64.
        extreme = {"w": torch.full((4, 4), 1e30, dtype=torch.float32)}
        clipped, was_clipped, orig_norm = run_flower_sim.clip_update_l2(extreme, max_norm=5.0)
        self.assertTrue(was_clipped)
        self.assertTrue(np.isfinite(orig_norm))
        new_norm = float(torch.linalg.norm(clipped["w"]).item())
        self.assertLessEqual(new_norm, 5.0 + 1e-4)
        self.assertTrue(torch.all(torch.isfinite(clipped["w"])))

        # End-to-end through verify_and_aggregate_round alongside a benign update
        registry, client_sks = run_flower_sim.provision_client_identities(2)
        model_hash = hashlib.sha256(b"clip-model").digest()
        kem_servers = {}
        pks = {}
        for p in ("p0", "p1"):
            k = oqs.KeyEncapsulation(run_flower_sim.KEM_ALG)
            pks[p] = k.generate_keypair()
            kem_servers[p] = k

        subs = [
            self._make_signed_submission(
                proxy_cid="p0", header_cid="client-0", sk_bytes=client_sks[0],
                delta={"w": torch.full((4, 4), 0.1, dtype=torch.float32)},
                server_round=1, key_epoch=1, model_hash=model_hash, server_pk=pks["p0"],
            ),
            self._make_signed_submission(
                proxy_cid="p1", header_cid="client-1", sk_bytes=client_sks[1],
                delta={"w": torch.full((4, 4), 1e30, dtype=torch.float32)},
                server_round=1, key_epoch=1, model_hash=model_hash, server_pk=pks["p1"],
            ),
        ]
        deltas, weights, stats = run_flower_sim.verify_and_aggregate_round(
            server_round=1,
            expected_model_hash=model_hash,
            expected_key_epoch=1,
            submissions=subs,
            trusted_registry=registry,
            kem_servers=kem_servers,
            session_keys={},
            replay_cache=pqc_crypto.ReplayProtectionCache(),
            expected_shapes={"w": (4, 4)},
            max_update_norm=5.0,
        )
        self.assertEqual(stats["verified"], 2)
        self.assertEqual(stats["clipped"], 1)
        agg = sum(w * d["w"] for w, d in zip(weights, deltas))
        self.assertTrue(torch.all(torch.isfinite(agg)))
        self.assertLessEqual(float(torch.linalg.norm(agg).item()), 5.0 + 1e-3)

    def test_twenty_duplicate_signed_packets_count_as_one_vote(self):
        registry, client_sks = run_flower_sim.provision_client_identities(1)
        model_hash = hashlib.sha256(b"dedup-model").digest()
        k = oqs.KeyEncapsulation(run_flower_sim.KEM_ALG)
        pk = k.generate_keypair()

        # 20 distinct signed packets (each with a fresh nonce & KEM ct) from the same client-0.
        subs = [
            self._make_signed_submission(
                proxy_cid="p0", header_cid="client-0", sk_bytes=client_sks[0],
                delta={"w": torch.full((4, 4), 1.0, dtype=torch.float32)},
                server_round=1, key_epoch=1, model_hash=model_hash, server_pk=pk,
            )
            for _ in range(20)
        ]
        deltas, weights, stats = run_flower_sim.verify_and_aggregate_round(
            server_round=1,
            expected_model_hash=model_hash,
            expected_key_epoch=1,
            submissions=subs,
            trusted_registry=registry,
            kem_servers={"p0": k},
            session_keys={},
            replay_cache=pqc_crypto.ReplayProtectionCache(),
            expected_shapes={"w": (4, 4)},
        )
        self.assertEqual(stats["verified"], 1)
        self.assertEqual(stats["duplicates_rejected"], 19)
        self.assertEqual(stats["rejected"], 19)
        self.assertEqual(len(deltas), 1)
        self.assertEqual(weights, [1.0])

    def test_tampered_server_kem_key_or_model_rejected(self):
        server_signer = pqc_crypto.MLDSASigner("ML-DSA-65")
        server_kem = oqs.KeyEncapsulation(run_flower_sim.KEM_ALG)
        kem_pk = server_kem.generate_keypair()
        params = [np.ones((4, 4), dtype=np.float32)]
        model_hash = run_flower_sim.compute_model_hash(params)

        mdl_sig, _ = server_signer.sign_server_model(1, 1, model_hash, run_id=RUN_ID)
        kem_sig, _ = server_signer.sign_server_kem_pk(1, 1, "proxy-0", kem_pk, run_id=RUN_ID)

        # Valid broadcast passes.
        run_flower_sim.verify_server_broadcast(
            server_round=1, key_epoch=1, target_id="proxy-0",
            parameters=params, run_id=RUN_ID, model_sig=mdl_sig,
            server_kem_pk=kem_pk, kem_pk_sig=kem_sig, server_public_key=server_signer.public_key,
        )

        # Tampered global model weights rejected.
        bad_params = [params[0].copy()]
        bad_params[0][0, 0] += 0.5
        with self.assertRaises(ValueError):
            run_flower_sim.verify_server_broadcast(
                server_round=1, key_epoch=1, target_id="proxy-0",
                parameters=bad_params, run_id=RUN_ID, model_sig=mdl_sig,
                server_kem_pk=kem_pk, kem_pk_sig=kem_sig, server_public_key=server_signer.public_key,
            )

        # Tampered server ML-KEM public key rejected.
        bad_kem_pk = bytes([kem_pk[0] ^ 0xFF]) + kem_pk[1:]
        with self.assertRaises(ValueError):
            run_flower_sim.verify_server_broadcast(
                server_round=1, key_epoch=1, target_id="proxy-0",
                parameters=params, run_id=RUN_ID, model_sig=mdl_sig,
                server_kem_pk=bad_kem_pk, kem_pk_sig=kem_sig, server_public_key=server_signer.public_key,
            )

        # Wrong target_id binding rejected.
        with self.assertRaises(ValueError):
            run_flower_sim.verify_server_broadcast(
                server_round=1, key_epoch=1, target_id="proxy-99",
                parameters=params, run_id=RUN_ID, model_sig=mdl_sig,
                server_kem_pk=kem_pk, kem_pk_sig=kem_sig, server_public_key=server_signer.public_key,
            )

    def test_flower_summary_handshakes_only_rounds_1_and_6(self):
        import csv

        csv_path = REPO_ROOT / "flower_summary.csv"
        self.assertTrue(csv_path.exists())
        with csv_path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if "ML-KEM-768 Handshakes" in rows[0] and len(rows) == 8:
            hs_seq = [int(r["ML-KEM-768 Handshakes"]) for r in rows]
            self.assertEqual(hs_seq, [6, 0, 0, 0, 0, 6, 0, 0])


class _Federation:
    """In-process server and clients using the same protocol code as the Flower apps."""

    def __init__(self, num_clients: int = 3, rotation_interval: int = 5):
        torch.manual_seed(0)
        self.weights = {"w": torch.randn(64, 32), "b": torch.randn(32)}
        self.registry, self.sks = run_flower_sim.provision_client_identities(num_clients)
        self.signer = pqc_crypto.MLDSASigner("ML-DSA-65")
        self.server = run_flower_sim.ProtocolServer(
            trusted_registry=self.registry, signer=self.signer, run_id=RUN_ID,
            rotation_interval=rotation_interval,
        )
        self.states = {i: RecordDict() for i in range(num_clients)}

    def client_step(self, cid: int, ins, state=None) -> list[bytes]:
        return run_flower_sim.client_round(
            ins.parameters.tensors, ins.config,
            client_state=self.states[cid] if state is None else state,
            client_id=f"client-{cid}", target_id=f"p{cid}", secret_key=self.sks[cid],
            server_public_key=self.signer.public_key, run_id=RUN_ID,
            expected_shapes={k: tuple(v.shape) for k, v in self.weights.items()},
            train_fn=lambda w: {k: torch.full_like(v, 0.01) for k, v in w.items()},
        )

    def round(self, rnd: int, drop=(), tamper=()):
        """Runs one round. `drop` never replies; `tamper` replies with a corrupted signature."""
        sent = self.server.open_round(rnd, self.weights, [f"p{i}" for i in self.states])
        replies = {}
        for i in self.states:
            if i in drop:
                continue
            tensors = self.client_step(i, sent[f"p{i}"])
            if i in tamper:
                tensors[1] = bytes([tensors[1][0] ^ 1]) + tensors[1][1:]
            replies[f"p{i}"] = tensors
        _, _, stats = self.server.close_round(replies)
        return sent, replies, stats


class TestProtocolEnforcement(unittest.TestCase):
    def test_rotation_schedule_live(self):
        fed = _Federation()
        self.assertEqual([fed.round(r)[2]["handshakes"] for r in range(1, 9)], [3, 0, 0, 0, 0, 3, 0, 0])

    def test_server_rejects_stale_and_invented_epochs(self):
        for epoch in (1, 987654):
            with self.subTest(epoch=epoch):
                fed = _Federation(num_clients=1)
                for r in range(1, 6):
                    fed.round(r)
                fed.server.open_round(6, fed.weights, ["p0"])  # server is now in epoch 2
                model_hash = run_flower_sim.compute_model_hash([v.numpy() for v in fed.weights.values()])
                kem_ct = b""
                if epoch == 1:  # keep using the genuine cached epoch-1 session
                    rec = fed.states[0].config_records[run_flower_sim.SESSION_RECORD_KEY]
                    key, ct_hash = rec["session_key"], rec["kem_ct_hash"]
                else:
                    pk = fed.server.kem_public_keys["p0"]
                    kem_ct, secret = oqs.KeyEncapsulation("ML-KEM-768").encap_secret(pk)
                    key = pqc_crypto.derive_session_key(secret, key_epoch=epoch)
                    ct_hash = hashlib.sha256(kem_ct).digest()
                hdr = pqc_crypto.PacketHeader(1, "client-0", 6, model_hash, epoch, ct_hash).to_bytes()
                nonce = os.urandom(12)
                body = compression.compress_gradients(fed.weights, 1.0, True)
                packet = hdr + nonce + AESGCM(key).encrypt(nonce, body, hdr)
                sig = oqs.Signature("ML-DSA-65", secret_key=fed.sks[0]).sign(packet)
                _, _, stats = fed.server.close_round({"p0": [packet, sig] + ([kem_ct] if kem_ct else [])})
                self.assertEqual((stats["verified"], stats["rejected"]), (0, 1))

    def test_client_rejects_replayed_or_foreign_broadcasts(self):
        fed = _Federation()
        old, _, _ = fed.round(1)
        fed.round(2)
        with self.assertRaisesRegex(ValueError, "[Ss]tale"):
            fed.client_step(0, old["p0"])
        with self.assertRaisesRegex(ValueError, "[Ss]tale"):
            fed.client_step(0, fed.server.open_round(2, fed.weights, ["p0"])["p0"])

        # A broadcast validly signed for another run or another client is refused by a fresh client.
        other = _Federation()
        other.server.run_id = b"\x08" * 16
        other.server.signer = fed.signer
        with self.assertRaisesRegex(ValueError, "signature"):
            fed.client_step(0, other.server.open_round(3, fed.weights, ["p0"])["p0"])
        fresh = _Federation()
        with self.assertRaisesRegex(ValueError, "signature"):
            fresh.client_step(0, fresh.server.open_round(1, fresh.weights, ["p0", "p1"])["p1"])

    def test_client_rejects_signed_epoch_rollback(self):
        signer = pqc_crypto.MLDSASigner("ML-DSA-65")
        params = [np.ones((2, 2), dtype=np.float32)]
        sig, _ = signer.sign_server_model(7, 1, run_flower_sim.compute_model_hash(params), run_id=RUN_ID)
        with self.assertRaisesRegex(ValueError, "Stale server key epoch"):
            run_flower_sim.verify_server_broadcast(
                server_round=7, key_epoch=1, target_id="p0", parameters=params, model_sig=sig,
                server_kem_pk=None, kem_pk_sig=None, server_public_key=signer.public_key,
                run_id=RUN_ID, last_round=6, last_key_epoch=2,
            )

    def test_client_dropped_in_rekey_round_rejoins_next_round(self):
        fed = _Federation()
        for r in range(1, 6):
            fed.round(r)
        _, _, s6 = fed.round(6, drop={0})
        self.assertEqual((s6["verified"], s6["failures"], s6["handshakes"]), (2, 1, 2))
        sent, _, s7 = fed.round(7)
        self.assertEqual((s7["verified"], s7["failures"], s7["handshakes"]), (3, 0, 1))
        self.assertIn("server_kem_pk", sent["p0"].config)
        self.assertNotIn("server_kem_pk", sent["p1"].config)
        self.assertEqual(fed.round(8)[2]["handshakes"], 0)

    def test_rejected_update_and_lost_client_state_recover(self):
        fed = _Federation()
        fed.round(1)
        self.assertEqual(fed.round(2, tamper={1})[2]["verified"], 2)
        self.assertEqual(fed.round(3)[2]["verified"], 3)

        fed.states[2] = RecordDict()  # client 2 rebooted and lost its session
        sent = fed.server.open_round(4, fed.weights, ["p0", "p1", "p2"])
        with self.assertRaises(ValueError):
            fed.client_step(2, sent["p2"])
        fed.server.close_round({f"p{i}": fed.client_step(i, sent[f"p{i}"]) for i in (0, 1)})
        self.assertEqual(fed.round(5)[2]["verified"], 3)

    def test_round_with_no_replies_is_survivable(self):
        fed = _Federation()
        _, _, s1 = fed.round(1, drop={0, 1, 2})
        self.assertEqual((s1["verified"], s1["failures"]), (0, 3))
        self.assertEqual(fed.round(2)[2]["verified"], 3)


class TestRealByteAccounting(unittest.TestCase):
    MAX_FRAMING_PER_MESSAGE = 1024

    def test_ledger_matches_bytes_handed_to_flower(self):
        """Compares the ledger with protobuf sizes measured independently of it."""
        fed = _Federation()
        for rnd, drop, tamper in ((1, (), ()), (2, (), (1,)), (3, (0,), ())):
            with self.subTest(round=rnd):
                sent, replies, stats = fed.round(rnd, drop=drop, tamper=tamper)
                wire = sum(run_flower_sim.serialized_fitins_bytes(i) for i in sent.values())
                wire += sum(
                    run_flower_sim.serialized_fitres_bytes(run_flower_sim.make_fit_res(t, 100))
                    for t in replies.values()
                )
                gap = wire - stats["ledger"].total_wire_bytes
                self.assertGreater(gap, 0)
                self.assertLessEqual(gap, self.MAX_FRAMING_PER_MESSAGE * (len(sent) + len(replies)))

    def test_rejected_and_unparseable_traffic_is_counted(self):
        fed = _Federation()
        _, replies, stats = fed.round(1, tamper={0, 1, 2})
        received = sum(len(t) for ts in replies.values() for t in ts)
        self.assertEqual(stats["verified"], 0)
        self.assertEqual(stats["rejected_bytes"], received)
        sent = fed.server.open_round(2, fed.weights, ["p0"])
        _, _, stats = fed.server.close_round({"p0": [b"junk" * 100]})
        downlink = len(sent["p0"].parameters.tensors[0])
        self.assertEqual(stats["ledger"].uplink_payload_bytes, 400)
        self.assertEqual(stats["ledger"].downlink_model_bytes, downlink)

    def test_dropped_client_downlink_is_still_counted(self):
        full = _Federation().round(1)[2]["ledger"].downlink_model_bytes
        self.assertEqual(_Federation().round(1, drop={0})[2]["ledger"].downlink_model_bytes, full)


if __name__ == "__main__":
    unittest.main(verbosity=2)
