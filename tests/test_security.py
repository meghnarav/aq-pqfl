"""
Security and protocol regression tests:
  1. Strict non-pickle binary gradient format & bounds checking (`compression.py`).
  2. HKDF-SHA256 derivation, explicit authenticated header AAD, ML-DSA-65 signature
     over `header || nonce || ciphertext`, and replay protection (`pqc_crypto.py`).
  3. The round protocol shared by Flower and the benchmarks (`fl_protocol.py`): trusted
     public-key registry, key epochs, dropout recovery, INT8 downlink, and byte accounting.
  4. Reproducible in-process training runs (`fl_simulation.py`).
  5. Robust aggregation against registered clients that turn malicious.
  6. N-BaIoT preparation without train/test leakage, and one client per device.
  7. Transport results are kept per transport (`run_transport_eval.py`).
"""

import ast
import dataclasses
import hashlib
import os
import pickle
import struct
import sys
import tempfile
import tracemalloc
import unittest
import zlib
from contextlib import chdir
from pathlib import Path
from unittest import mock

import numpy as np
import oqs
import torch
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from flwr.common import RecordDict

import compression
import fl_protocol
import fl_simulation
import model_and_data
import pqc_crypto
import prepare_nbaiot
import run_flower_sim
import run_transport_eval


REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_ID = b"\x07" * 16


def _sample_delta() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        "layer1.weight": torch.randn(8, 6, dtype=torch.float32),
        "layer1.bias": torch.randn(8, dtype=torch.float32),
    }


def _shapes(state: dict[str, torch.Tensor]) -> dict[str, tuple[int, ...]]:
    return {k: tuple(v.shape) for k, v in state.items()}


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
            compression.decompress_gradients(raw_evil, expected_shapes={"w": (4,)})
        self.assertFalse(_EvilPickle.executed)

        zlib_evil = zlib.compress(raw_evil)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(zlib_evil, expected_shapes={"w": (4,)})
        self.assertFalse(_EvilPickle.executed)

    def test_oversized_compressed_and_zip_bomb_rejected(self):
        small_blob = compression.compress_gradients(_sample_delta(), top_k_ratio=0.2, quantize_int8=True)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(small_blob, expected_shapes=_shapes(_sample_delta()), max_compressed_bytes=len(small_blob) - 1)

        bomb = zlib.compress(b"\x00" * (2 * 1024 * 1024), level=9)
        self.assertLess(len(bomb), 10_000)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(bomb, expected_shapes={"w": (4,)}, max_decompressed_bytes=64 * 1024)

    def test_out_of_bounds_and_duplicate_indices_rejected(self):
        oob_idx = np.array([0, 12], dtype="<u2").tobytes()  # numel=10 -> index 12 is OOB
        vals = np.array([1, 2], dtype="<i1").tobytes()
        flags = compression.FLAG_QUANTIZED | compression.FLAG_SPARSE | compression.FLAG_IDX_UINT16
        blob_oob = _build_raw_binary_layer("w", (10,), flags, 0.1, 2, oob_idx, vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_oob, expected_shapes={"w": (10,)})

        dup_idx = np.array([3, 3], dtype="<u2").tobytes()
        blob_dup = _build_raw_binary_layer("w", (10,), flags, 0.1, 2, dup_idx, vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_dup, expected_shapes={"w": (10,)})

    def test_non_finite_values_and_bad_scale_rejected(self):
        nan_vals = np.array([0.0, float("nan"), 1.0, 2.0], dtype="<f4").tobytes()
        blob_nan = _build_raw_binary_layer("w", (4,), 0, 1.0, 4, b"", nan_vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_nan, expected_shapes={"w": (4,)})

        inf_vals = np.array([0.0, float("inf"), 1.0, 2.0], dtype="<f4").tobytes()
        blob_inf = _build_raw_binary_layer("w", (4,), 0, 1.0, 4, b"", inf_vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_inf, expected_shapes={"w": (4,)})

        q_vals = np.array([1, 2, 3, 4], dtype="<i1").tobytes()
        blob_bad_scale = _build_raw_binary_layer("w", (4,), compression.FLAG_QUANTIZED, float("nan"), 4, b"", q_vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_bad_scale, expected_shapes={"w": (4,)})

    def test_shape_mismatch_and_trailing_bytes_rejected(self):
        delta = _sample_delta()
        blob = compression.compress_gradients(delta, top_k_ratio=0.5, quantize_int8=True)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob, expected_shapes={"layer1.weight": (2, 2), "layer1.bias": (8,)})

        raw = zlib.decompress(blob) + b"\xde\xad"
        with self.assertRaisesRegex(ValueError, "Trailing"):
            compression.decompress_gradients(zlib.compress(raw), expected_shapes=_shapes(delta))

        # Bytes appended after the zlib stream itself, which zlib silently ignores.
        with self.assertRaisesRegex(ValueError, "Trailing"):
            compression.decompress_gradients(blob + b"\xde\xad", expected_shapes=_shapes(delta))

    def test_schema_is_mandatory_and_checked_before_allocating(self):
        with self.assertRaises(TypeError):
            compression.decompress_gradients(compression.compress_gradients(_sample_delta()))

        # A few bytes that declare a two-million-element layer must not be expanded.
        flags = compression.FLAG_QUANTIZED | compression.FLAG_SPARSE | compression.FLAG_IDX_DELTA_VARINT
        huge = _build_raw_binary_layer("w", (2_000_000,), flags, 0.1, 1, bytes([0]), b"\x01")
        tracemalloc.start()
        try:
            with self.assertRaisesRegex(ValueError, "Shape mismatch"):
                compression.decompress_gradients(huge, expected_shapes={"w": (4,)})
            self.assertLess(tracemalloc.get_traced_memory()[1], 256 * 1024)
        finally:
            tracemalloc.stop()

    def test_scalar_tensors_round_trip(self):
        """BatchNorm's `num_batches_tracked` is a 0-dimensional tensor."""
        state = torch.nn.BatchNorm1d(3).state_dict()
        state["num_batches_tracked"] += 7
        for top_k, int8 in ((1.0, False), (0.2, True)):
            with self.subTest(top_k=top_k, int8=int8):
                blob = compression.compress_gradients(state, top_k_ratio=top_k, quantize_int8=int8)
                out = compression.decompress_gradients(blob, expected_shapes=_shapes(state))
                self.assertEqual(out["num_batches_tracked"].shape, torch.Size([]))
                self.assertAlmostEqual(out["num_batches_tracked"].item(), 7.0, places=4)

    def test_varint_delta_malformed_inputs_rejected(self):
        flags = compression.FLAG_QUANTIZED | compression.FLAG_SPARSE | compression.FLAG_IDX_DELTA_VARINT
        vals = np.array([1, 2], dtype="<i1").tobytes()

        # Duplicate index via zero delta on second entry: [3, 0] -> indices [3, 3]
        blob_dup = _build_raw_binary_layer("w", (10,), flags, 0.1, 2, bytes([3, 0]), vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_dup, expected_shapes={"w": (10,)})

        # Out-of-bounds cumulative index: [6, 5] -> indices [6, 11] >= numel=10
        blob_oob = _build_raw_binary_layer("w", (10,), flags, 0.1, 2, bytes([6, 5]), vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_oob, expected_shapes={"w": (10,)})

        # Overflow / unterminated varint (> 35 shift bits)
        blob_ovf = _build_raw_binary_layer("w", (10,), flags, 0.1, 2, bytes([0x80] * 8 + [0x01]), vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_ovf, expected_shapes={"w": (10,)})

        # Conflicting index flags (varint + uint16)
        blob_conflict = _build_raw_binary_layer("w", (10,), flags | compression.FLAG_IDX_UINT16, 0.1, 2, bytes([1, 1]), vals)
        with self.assertRaises(ValueError):
            compression.decompress_gradients(blob_conflict, expected_shapes={"w": (10,)})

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

    def test_classical_suite_primitives(self):
        server = pqc_crypto.KEMServer("X25519")
        ct, secret = pqc_crypto.kem_encapsulate("X25519", server.public_key)
        self.assertEqual((len(server.public_key), len(ct)), (32, 32))
        self.assertEqual(server.decapsulate(ct), secret)
        self.assertNotEqual(pqc_crypto.KEMServer("X25519").decapsulate(ct), secret)
        # Same public values but the wrong private key: the secret must not follow from what is sent.
        eavesdropper = pqc_crypto.KEMServer("X25519")
        eavesdropper.public_key = server.public_key
        self.assertNotEqual(eavesdropper.decapsulate(ct), secret)

        signer = pqc_crypto.Signer("Ed25519")
        restored = pqc_crypto.Signer("Ed25519", secret_key=signer.export_secret_key())
        sig, _ = restored.sign(b"msg")
        self.assertEqual(len(sig), 64)
        self.assertTrue(pqc_crypto.Signer.verify(b"msg", sig, signer.public_key, "Ed25519")[0])
        self.assertFalse(pqc_crypto.Signer.verify(b"other", sig, signer.public_key, "Ed25519")[0])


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
        client_kem = oqs.KeyEncapsulation(fl_protocol.KEM_ALG)
        kem_ct, shared = client_kem.encap_secret(server_pk)
        kem_ct_hash = hashlib.sha256(kem_ct).digest()
        sess_key = pqc_crypto.derive_session_key(
            shared, kem_alg=fl_protocol.KEM_ALG, protocol_version=1, key_epoch=key_epoch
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
        signer = oqs.Signature(fl_protocol.SIG_ALG, secret_key=sk_bytes)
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
        registry, client_sks = fl_protocol.provision_client_identities(2)
        rogue = oqs.Signature(fl_protocol.SIG_ALG)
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
            k = pqc_crypto.KEMServer()
            pks[p] = k.public_key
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
        deltas, weights, stats = fl_protocol.verify_and_aggregate_round(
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
        d_rep, w_rep, s_rep = fl_protocol.verify_and_aggregate_round(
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
        registry, client_sks = fl_protocol.provision_client_identities(1)
        k = pqc_crypto.KEMServer()
        pk = k.public_key

        stale_hash = hashlib.sha256(b"old-model").digest()
        cur_hash = hashlib.sha256(b"new-model").digest()
        sub = self._make_signed_submission(
            proxy_cid="p0", header_cid="client-0", sk_bytes=client_sks[0],
            delta={"w": torch.ones(2, 2)}, server_round=2, key_epoch=1,
            model_hash=stale_hash, server_pk=pk,
        )

        deltas, weights, stats = fl_protocol.verify_and_aggregate_round(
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
        for name in ("run_flower_sim.py", "fl_protocol.py"):
            src = (REPO_ROOT / name).read_text(encoding="utf-8")
            for forbidden in ("mldsa.sk", "mldsa.pk", "session.key", "TemporaryDirectory"):
                self.assertNotIn(forbidden, src)
        self.assertFalse(hasattr(run_flower_sim, "_WORKER_SESSIONS"))

    def test_extreme_1e30_update_clipped_without_overflow_or_destruction(self):
        # Raw Float32 1e30 squared overflows float32 -> inf; clip_update_l2 uses float64.
        extreme = {"w": torch.full((4, 4), 1e30, dtype=torch.float32)}
        clipped, was_clipped, orig_norm = fl_protocol.clip_update_l2(extreme, max_norm=5.0)
        self.assertTrue(was_clipped)
        self.assertTrue(np.isfinite(orig_norm))
        new_norm = float(torch.linalg.norm(clipped["w"]).item())
        self.assertLessEqual(new_norm, 5.0 + 1e-4)
        self.assertTrue(torch.all(torch.isfinite(clipped["w"])))

        # End-to-end through verify_and_aggregate_round alongside a benign update
        registry, client_sks = fl_protocol.provision_client_identities(2)
        model_hash = hashlib.sha256(b"clip-model").digest()
        kem_servers = {}
        pks = {}
        for p in ("p0", "p1"):
            k = pqc_crypto.KEMServer()
            pks[p] = k.public_key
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
        deltas, weights, stats = fl_protocol.verify_and_aggregate_round(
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
        registry, client_sks = fl_protocol.provision_client_identities(1)
        model_hash = hashlib.sha256(b"dedup-model").digest()
        k = pqc_crypto.KEMServer()
        pk = k.public_key

        # 20 distinct signed packets (each with a fresh nonce & KEM ct) from the same client-0.
        subs = [
            self._make_signed_submission(
                proxy_cid="p0", header_cid="client-0", sk_bytes=client_sks[0],
                delta={"w": torch.full((4, 4), 1.0, dtype=torch.float32)},
                server_round=1, key_epoch=1, model_hash=model_hash, server_pk=pk,
            )
            for _ in range(20)
        ]
        deltas, weights, stats = fl_protocol.verify_and_aggregate_round(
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
        server_signer = pqc_crypto.Signer("ML-DSA-65")
        server_kem = oqs.KeyEncapsulation(fl_protocol.KEM_ALG)
        kem_pk = server_kem.generate_keypair()
        params = [np.ones((4, 4), dtype=np.float32)]
        model_hash = fl_protocol.compute_model_hash(params)

        mdl_sig, _ = server_signer.sign_server_model(1, 1, model_hash, run_id=RUN_ID)
        kem_sig, _ = server_signer.sign_server_kem_pk(1, 1, "proxy-0", kem_pk, run_id=RUN_ID)

        # Valid broadcast passes.
        fl_protocol.verify_server_broadcast(
            server_round=1, key_epoch=1, target_id="proxy-0",
            parameters=params, run_id=RUN_ID, model_sig=mdl_sig,
            server_kem_pk=kem_pk, kem_pk_sig=kem_sig, server_public_key=server_signer.public_key,
        )

        # Tampered global model weights rejected.
        bad_params = [params[0].copy()]
        bad_params[0][0, 0] += 0.5
        with self.assertRaises(ValueError):
            fl_protocol.verify_server_broadcast(
                server_round=1, key_epoch=1, target_id="proxy-0",
                parameters=bad_params, run_id=RUN_ID, model_sig=mdl_sig,
                server_kem_pk=kem_pk, kem_pk_sig=kem_sig, server_public_key=server_signer.public_key,
            )

        # Tampered server ML-KEM public key rejected.
        bad_kem_pk = bytes([kem_pk[0] ^ 0xFF]) + kem_pk[1:]
        with self.assertRaises(ValueError):
            fl_protocol.verify_server_broadcast(
                server_round=1, key_epoch=1, target_id="proxy-0",
                parameters=params, run_id=RUN_ID, model_sig=mdl_sig,
                server_kem_pk=bad_kem_pk, kem_pk_sig=kem_sig, server_public_key=server_signer.public_key,
            )

        # Wrong target_id binding rejected.
        with self.assertRaises(ValueError):
            fl_protocol.verify_server_broadcast(
                server_round=1, key_epoch=1, target_id="proxy-99",
                parameters=params, run_id=RUN_ID, model_sig=mdl_sig,
                server_kem_pk=kem_pk, kem_pk_sig=kem_sig, server_public_key=server_signer.public_key,
            )


class _Federation:
    """In-process server and clients using the same protocol code as the Flower apps."""

    def __init__(
        self, num_clients: int = 3, rotation_interval: int | None = 5,
        suite: fl_protocol.Suite = fl_protocol.POST_QUANTUM, downlink_mode: str = "float32", weights=None,
    ):
        torch.manual_seed(0)
        self.weights = weights or {"w": torch.randn(64, 32), "b": torch.randn(32)}
        self.suite, self.downlink_mode = suite, downlink_mode
        self.registry, self.sks = fl_protocol.provision_client_identities(num_clients, suite.sig_alg)
        self.signer = pqc_crypto.Signer(suite.sig_alg)
        self.received: dict[int, dict] = {}
        self.server = fl_protocol.ProtocolServer(
            trusted_registry=self.registry, signer=self.signer, run_id=RUN_ID,
            rotation_interval=rotation_interval, suite=suite, downlink_mode=downlink_mode,
        )
        self.states = {i: RecordDict() for i in range(num_clients)}

    def client_step(self, cid: int, ins, state=None) -> list[bytes]:
        def train_fn(weights):
            self.received[cid] = weights
            return {k: torch.full(v.shape, 0.01) for k, v in weights.items()}

        return fl_protocol.client_round(
            ins.parameters.tensors, ins.config,
            client_state=self.states[cid] if state is None else state,
            client_id=f"client-{cid}", target_id=f"p{cid}", secret_key=self.sks[cid],
            server_public_key=self.signer.public_key, run_id=RUN_ID,
            expected_shapes={k: tuple(v.shape) for k, v in self.weights.items()},
            train_fn=train_fn, suite=self.suite, downlink_mode=self.downlink_mode,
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
        deltas, agg_weights, stats = self.server.close_round(replies)
        self.weights = self.server.apply_updates(self.weights, deltas, agg_weights)
        return sent, replies, stats


class TestProtocolEnforcement(unittest.TestCase):
    def test_rotation_schedule_live(self):
        for suite in (fl_protocol.POST_QUANTUM, fl_protocol.CLASSICAL):
            for interval, expected in ((5, [3, 0, 0, 0, 0, 3, 0, 0]), (1, [3] * 8), (None, [3] + [0] * 7)):
                with self.subTest(suite=suite, interval=interval):
                    fed = _Federation(rotation_interval=interval, suite=suite)
                    stats = [fed.round(r)[2] for r in range(1, 9)]
                    self.assertEqual([s["handshakes"] for s in stats], expected)
                    self.assertEqual([s["verified"] for s in stats], [3] * 8)

    def test_tampering_with_any_packet_field_is_rejected(self):
        """Each field is changed twice: under the old signature, and re-signed by the real client."""
        fed = _Federation(num_clients=2)
        fed.round(1)
        sent = fed.server.open_round(2, fed.weights, ["p0"])
        good = fed.client_step(0, sent["p0"])
        header, _, nonce, ciphertext = pqc_crypto.split_packet(good[0])
        other = hashlib.sha256(b"other").digest()

        def packet(nonce=nonce, ciphertext=ciphertext, **changes):
            return dataclasses.replace(header, **changes).to_bytes() + nonce + ciphertext

        def flip(b):
            return bytes([b[0] ^ 1]) + b[1:]

        bad = {
            "round": packet(round=3), "client_id": packet(client_id="client-1"),
            "model_hash": packet(model_hash=other), "key_epoch": packet(key_epoch=2),
            "kem_ciphertext_hash": packet(kem_ciphertext_hash=other),
            "nonce": packet(nonce=flip(nonce)), "ciphertext": packet(ciphertext=flip(ciphertext)),
        }
        own_key = pqc_crypto.Signer(secret_key=fed.sks[0])
        for field, pkt in bad.items():
            for signature in (good[1], own_key.sign(pkt)[0]):
                with self.subTest(field=field, resigned=signature is not good[1]):
                    self.assertEqual(fed.server.close_round({"p0": [pkt, signature]})[2]["verified"], 0)

        # None of the rejected packets used up the genuine one, which works exactly once.
        self.assertEqual(fed.server.close_round({"p0": good})[2]["verified"], 1)
        self.assertEqual(fed.server.close_round({"p0": good})[2]["verified"], 0)

    def test_aggregate_does_not_depend_on_arrival_order(self):
        results = []
        for order in (1, -1):
            fed = _Federation()
            sent = fed.server.open_round(1, fed.weights, ["p0", "p1", "p2"])
            replies = {f"p{i}": fed.client_step(i, sent[f"p{i}"]) for i in range(3)}
            _, _, stats = fed.server.close_round(dict(list(replies.items())[::order]))
            results.append(stats["verified_cids"])
        self.assertEqual(results[0], results[1])

    def test_server_rejects_stale_and_invented_epochs(self):
        for epoch in (1, 987654):
            with self.subTest(epoch=epoch):
                fed = _Federation(num_clients=1)
                for r in range(1, 6):
                    fed.round(r)
                fed.server.open_round(6, fed.weights, ["p0"])  # server is now in epoch 2
                model_hash = fl_protocol.compute_model_hash([v.numpy() for v in fed.weights.values()])
                kem_ct = b""
                if epoch == 1:  # keep using the genuine cached epoch-1 session
                    rec = fed.states[0].config_records[fl_protocol.SESSION_RECORD_KEY]
                    key, ct_hash = rec["session_key"], rec["kem_ct_hash"]
                else:
                    pk = fed.server.kem_servers["p0"].public_key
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
        signer = pqc_crypto.Signer("ML-DSA-65")
        params = [np.ones((2, 2), dtype=np.float32)]
        sig, _ = signer.sign_server_model(7, 1, fl_protocol.compute_model_hash(params), run_id=RUN_ID)
        with self.assertRaisesRegex(ValueError, "Stale server key epoch"):
            fl_protocol.verify_server_broadcast(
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


class TestInt8Downlink(unittest.TestCase):
    def _assert_in_sync(self, fed, before, clients):
        for cid in clients:
            for k, v in before.items():
                self.assertTrue(torch.equal(fed.received[cid][k], v), f"client {cid} drifted on {k}")

    def test_clients_reconstruct_the_exact_model_and_fall_back_to_a_snapshot(self):
        fed = _Federation(downlink_mode="int8")
        expected_base = {1: (None,) * 3, 2: (1, 1, 1), 3: (2, 2, 2), 4: (None, 3, 3), 5: (4, 4, 4)}
        for rnd, bases in expected_base.items():
            before = {k: v.clone() for k, v in fed.weights.items()}
            drop = {0} if rnd == 3 else set()  # client 0 misses round 3, so it needs a snapshot in 4
            sent, _, stats = fed.round(rnd, drop=drop)
            self.assertEqual(tuple(sent[f"p{i}"].config.get("base_round") for i in range(3)), bases)
            self.assertEqual(stats["verified"], 3 - len(drop))
            self._assert_in_sync(fed, before, {0, 1, 2} - drop)

    def test_lost_model_cache_and_tampered_delta_are_refused(self):
        fed = _Federation(downlink_mode="int8")
        fed.round(1)
        sent = fed.server.open_round(2, fed.weights, ["p0", "p1", "p2"])
        with self.assertRaisesRegex(ValueError, "cached model"):
            fed.client_step(0, sent["p0"], state=RecordDict())
        wrong = compression.compress_gradients({k: v * 0 + 1 for k, v in fed.weights.items()}, 1.0, True)
        sent["p1"].parameters.tensors[0] = wrong
        with self.assertRaisesRegex(ValueError, "signature on global model"):
            fed.client_step(1, sent["p1"])

    def test_round_without_updates_falls_back_to_a_snapshot(self):
        fed = _Federation(downlink_mode="int8")
        fed.round(1)
        fed.round(2, drop={0, 1, 2})
        sent, _, stats = fed.round(3)
        self.assertNotIn("base_round", sent["p0"].config)
        self.assertEqual(stats["verified"], 3)

    def test_batchnorm_model_in_both_downlink_modes(self):
        model = torch.nn.Sequential(torch.nn.Linear(6, 12), torch.nn.BatchNorm1d(12))
        for mode in ("float32", "int8"):
            with self.subTest(mode=mode):
                fed = _Federation(downlink_mode=mode, weights=dict(model.state_dict()))
                self.assertEqual([fed.round(r)[2]["verified"] for r in range(1, 4)], [3, 3, 3])
                model.load_state_dict(fed.weights)


class TestFederationRuns(unittest.TestCase):
    CFG = fl_simulation.FederationConfig(dataset="synthetic", num_clients=3, num_rounds=3)

    def test_same_seed_gives_identical_results(self):
        a, b = (fl_simulation.run_federation(self.CFG) for _ in range(2))
        self.assertEqual(a["update_norms"], b["update_norms"])
        self.assertEqual(a["accuracy"], b["accuracy"])
        self.assertEqual(a["ledger"], b["ledger"])
        c = fl_simulation.run_federation(dataclasses.replace(self.CFG, seed=7))
        self.assertNotEqual(a["update_norms"], c["update_norms"])

    def test_suite_changes_bytes_but_not_training(self):
        pq = fl_simulation.run_federation(self.CFG)
        classical = fl_simulation.run_federation(dataclasses.replace(self.CFG, suite=fl_protocol.CLASSICAL))
        self.assertEqual(pq["update_norms"], classical["update_norms"])
        self.assertEqual(pq["ledger"].uplink_payload_bytes, classical["ledger"].uplink_payload_bytes)
        # 3 clients: one key exchange each, then per round one model and one update signature,
        # plus one signature on the server's key-exchange key.
        self.assertEqual(pq["ledger"].kem_handshake_bytes, 3 * (1184 + 1088))
        self.assertEqual(classical["ledger"].kem_handshake_bytes, 3 * (32 + 32))
        self.assertEqual(pq["ledger"].dsa_signature_bytes, 3 * (3 * 2 + 1) * 3309)
        self.assertEqual(classical["ledger"].dsa_signature_bytes, 3 * (3 * 2 + 1) * 64)

    def test_rogue_participant_is_blocked_only_when_signatures_are_checked(self):
        for suite, verified, rejected in (
            (fl_protocol.POST_QUANTUM, 3, 1), (fl_protocol.CLASSICAL, 3, 1), (fl_protocol.UNAUTHENTICATED, 4, 0),
        ):
            with self.subTest(suite=suite):
                r = fl_simulation.run_federation(dataclasses.replace(self.CFG, suite=suite, attack_scale=5.0))
                self.assertEqual((r["verified"], r["rejected"]), ([verified] * 3, [rejected] * 3))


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


class TestRobustAggregation(unittest.TestCase):
    CFG = fl_simulation.FederationConfig(dataset="synthetic", num_clients=6, num_rounds=2, insiders=1)

    @staticmethod
    def _deltas(*values):
        return [{"w": torch.tensor(v, dtype=torch.float32)} for v in values]

    def _server(self, **kwargs):
        return fl_protocol.ProtocolServer(
            trusted_registry={}, signer=None, run_id=RUN_ID, suite=fl_protocol.UNAUTHENTICATED, **kwargs
        )

    def test_trimmed_mean_drops_extremes_per_coordinate(self):
        deltas = self._deltas([1.0, -90.0], [2.0, 1.0], [3.0, 2.0], [100.0, 3.0])
        change, selected = fl_protocol.robust_aggregate(deltas, "trimmed_mean", 1)
        self.assertEqual(change["w"].tolist(), [2.5, 1.5])
        self.assertIsNone(selected)

    def test_krum_returns_one_central_update_unchanged(self):
        deltas = self._deltas([9.0, 9.0], [1.0, 1.0], [1.1, 1.0], [1.0, 1.2], [0.7, 1.0])
        change, selected = fl_protocol.robust_aggregate(deltas, "krum", 1)
        # Reference scores: sum of the n - f - 2 = 2 smallest squared distances to other updates.
        pts = np.array([d["w"].tolist() for d in deltas])
        dist = ((pts[:, None] - pts[None]) ** 2).sum(-1)
        scores = [np.sort(np.delete(row, i))[:2].sum() for i, row in enumerate(dist)]
        self.assertEqual(selected, int(np.argmin(scores)))
        self.assertTrue(torch.equal(change["w"], deltas[selected]["w"]))

    def test_krum_distance_spans_all_layers(self):
        deltas = [{"a": torch.zeros(2), "b": torch.full((2,), v)} for v in (50.0, 0.0, 0.1, 0.2, 0.3)]
        self.assertNotEqual(fl_protocol.robust_aggregate(deltas, "krum", 1)[1], 0)

    def test_too_few_updates_skips_the_round_instead_of_averaging(self):
        weights = {"w": torch.zeros(1)}
        for aggregator, needed in (("trimmed_mean", 3), ("krum", 5)):
            with self.subTest(aggregator=aggregator):
                server = self._server(aggregator=aggregator, assumed_malicious=1)
                few = self._deltas(*[[1.0]] * (needed - 1))
                self.assertTrue(torch.equal(server.apply_updates(weights, few, [])["w"], weights["w"]))
                self.assertEqual(server.skipped_rounds, 1)
                enough = self._deltas(*[[1.0]] * needed)
                self.assertEqual(server.apply_updates(weights, enough, [])["w"].tolist(), [1.0])
                self.assertEqual(server.skipped_rounds, 1)

    def test_invalid_settings_are_refused(self):
        for kwargs in ({"aggregator": "median"}, {"aggregator": "krum", "assumed_malicious": 0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self._server(**kwargs)

    def test_insider_passes_every_protocol_check(self):
        r = fl_simulation.run_federation(self.CFG)
        self.assertEqual((r["verified"], r["rejected"]), ([7, 7], [0, 0]))

    def test_insider_update_is_the_configured_attack(self):
        honest = [{"w": torch.tensor([1.0, 2.0])}, {"w": torch.tensor([3.0, 2.0])}]
        for attack, expected in (("large_flip", [-10.0, -10.0]), ("small_flip", [-1.0, -1.0]), ("alie", [0.5, 2.0])):
            with self.subTest(attack=attack):
                poison = fl_simulation.insider_update(honest, attack)["w"]
                np.testing.assert_allclose(poison.numpy(), expected, atol=1e-6)

    def test_krum_choosing_an_insider_is_counted(self):
        def honest_mean(honest, _):
            return {k: torch.stack([d[k] for d in honest]).mean(dim=0) for k in honest[0]}

        cfg = dataclasses.replace(self.CFG, aggregator="krum", top_k_ratio=1.0, quantize_int8=False)
        with mock.patch.object(fl_simulation, "insider_update", honest_mean):
            r = fl_simulation.run_federation(cfg)
        self.assertEqual((r["krum_choices"], r["insider_selected"]), (["client-6", "client-6"], 2))

    def test_loud_insider_hurts_fedavg_but_not_robust_rules(self):
        cfg = dataclasses.replace(self.CFG, num_rounds=4, alpha=100.0, top_k_ratio=1.0, insiders=2, assumed_malicious=2)
        final = {
            a: fl_simulation.run_federation(dataclasses.replace(cfg, aggregator=a))["accuracy"][-1]
            for a in ("mean", "trimmed_mean", "krum")
        }
        self.assertGreater(final["trimmed_mean"], final["mean"] + 5)
        self.assertGreater(final["krum"], final["mean"] + 5)


class TestNBaIoT(unittest.TestCase):
    DEVICES, CLASSES = 9, 11

    @staticmethod
    def _csv(values) -> bytes:
        header = ",".join(f"f{i}" for i in range(prepare_nbaiot.NUM_FEATURES))
        rows = [",".join([str(v)] * prepare_nbaiot.NUM_FEATURES) for v in values]
        return "\r\n".join([header, *rows, ""]).encode()

    def _write_sample(self, folder: str, per_group: int = 6) -> None:
        """Small sample in the prepared format. Device 0 has only benign traffic."""
        rng = np.random.default_rng(0)
        arrays = {}
        for split in ("train", "test"):
            device, label = np.array([
                (d, c) for d in range(self.DEVICES) for c in range(1 if d == 0 else self.CLASSES)
                for _ in range(per_group)
            ]).T
            # Test features are shifted, so scaling with test statistics would be visible.
            x = rng.normal(100.0 if split == "test" else 5.0, 2.0, (len(label), prepare_nbaiot.NUM_FEATURES))
            arrays |= {f"{split}_x": x.astype(np.float32), f"{split}_y": label, f"{split}_device": device}
        np.savez(Path(folder) / "sample.npz", **arrays)

    def test_split_is_chronological_and_shares_no_rows(self):
        # 0..29 in time order, where the last rows repeat early ones.
        train, test = prepare_nbaiot.split_rows(self._csv([*range(30), 0, 1, 2, 29]), 100, 100)
        np.testing.assert_allclose(np.expm1(train[:, 0]), range(20), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.expm1(test[:, 0]), range(20, 30), rtol=1e-5)

    def test_sampling_spans_the_whole_period(self):
        train, test = prepare_nbaiot.split_rows(self._csv(range(300)), 10, 5)
        self.assertEqual((len(train), len(test)), (10, 5))
        np.testing.assert_allclose(np.expm1(train[[0, -1], 0]), [0, 199], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.expm1(test[[0, -1], 0]), [200, 299], rtol=1e-4)

    def test_huge_and_negative_values_stay_finite_and_ordered(self):
        train, _ = prepare_nbaiot.split_rows(self._csv([-1e5, 0, 1, 1e18, 5, 6]), 10, 10)
        self.assertTrue(np.isfinite(train).all())
        self.assertEqual(train[:, 0].tolist(), sorted(train[:, 0].tolist()))

    def test_malformed_csv_is_refused(self):
        with self.assertRaises(ValueError):
            prepare_nbaiot.split_rows(b"a,b\n1,2\n3,4\n", 1, 1)

    def test_each_client_is_one_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_sample(tmp)
            loaders, test_loader, counts, _, n_test = model_and_data.create_nbaiot_datasets(
                num_clients=9, samples_per_group=4, sample_dir=tmp
            )
            self.assertEqual(counts[0].tolist(), [4] + [0] * 10)
            self.assertEqual(counts[1:].tolist(), [[4] * 11] * 8)
            self.assertEqual([len(loader.dataset) for loader in loaders], [4] + [44] * 8)
            self.assertEqual(n_test, 6 * (1 + 8 * 11))
            with self.assertRaisesRegex(ValueError, "9"):
                model_and_data.create_nbaiot_datasets(num_clients=8, sample_dir=tmp)

    def test_scaling_uses_training_rows_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_sample(tmp)
            loaders, test_loader, *_ = model_and_data.create_nbaiot_datasets(num_clients=9, sample_dir=tmp)
            train = torch.cat([loader.dataset.tensors[0] for loader in loaders])
            self.assertAlmostEqual(float(train.mean()), 0.0, places=3)
            self.assertAlmostEqual(float(train.std()), 1.0, places=2)
            self.assertGreater(float(test_loader.dataset.tensors[0].mean()), 20)

    def test_seed_changes_the_training_sample_but_not_the_test_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_sample(tmp)
            a, b, c = (
                model_and_data.create_nbaiot_datasets(num_clients=9, samples_per_group=3, seed=s, sample_dir=tmp)
                for s in (1, 1, 2)
            )
            first = [d[0][1].dataset.tensors[0] for d in (a, b, c)]
            self.assertTrue(torch.equal(first[0], first[1]))
            self.assertFalse(torch.equal(first[0], first[2]))
            # Same test rows; only the scaling learned from the training sample differs.
            x, z = (d[1].dataset.tensors[0].double() for d in (a, c))
            x, z = ((t - t.mean(dim=0)) / t.std(dim=0) for t in (x, z))
            self.assertLess(float((x - z).abs().max()), 1e-3)

    def test_missing_data_says_how_to_get_it(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(FileNotFoundError, "prepare_nbaiot.py"):
            model_and_data.create_nbaiot_datasets(num_clients=9, sample_dir=tmp)

    def test_macro_f1_exposes_an_ignored_class(self):
        # 90 of class 0 all right, 10 of class 1 all predicted as class 0.
        confusion = np.array([[90, 0], [10, 0]])
        self.assertAlmostEqual(fl_simulation.macro_f1(confusion), 100 * (180 / 190) / 2)

    def test_other_datasets_do_not_overwrite_mnist_results(self):
        self.assertEqual(fl_simulation.output_path("mnist", "benchmark_summary.csv"), "benchmark_summary.csv")
        self.assertEqual(fl_simulation.output_path("nbaiot", "benchmark_summary.csv"), "nbaiot_benchmark_summary.csv")


class TestTransportOutputs(unittest.TestCase):
    def test_mqtt_run_does_not_overwrite_coap_results(self):
        row = {
            "transport": "MQTT", "updates": 1, "verified": 1, "sent_uplink_kb": 1.0, "total_fragments": 1,
            "avg_fragments": 1.0, "max_message_bytes": None, "mean_latency_ms": 1.0, "p95_latency_ms": 1.0,
            "throughput_kb_s": 1.0,
        }
        coap_files = [Path("transport_summary.csv"), Path("transport_results.png")]
        with (
            tempfile.TemporaryDirectory() as tmp,
            chdir(tmp),
            mock.patch.object(sys, "argv", ["run_transport_eval.py"]),
            mock.patch.object(run_transport_eval, "is_mosquitto_running", return_value=True),
            mock.patch.object(run_transport_eval, "client_messages", return_value=[b"x"]),
            mock.patch.object(run_transport_eval, "run_mqtt_benchmark", return_value=row),
        ):
            for path in coap_files:
                path.write_text("coap")
            run_transport_eval.main()
            self.assertEqual([p.read_text(errors="replace") for p in coap_files], ["coap", "coap"])
            self.assertTrue(Path("transport_mqtt_summary.csv").is_file())
            self.assertTrue(Path("transport_mqtt_results.png").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
