"""
Model Gradient Compression (Top-K Sparsification + INT8 Quantization)
and Constrained IoT Network MTU / Radio Energy Profiler.
"""

import math
import zlib
import pickle
import numpy as np
import torch


def compress_gradients(
    state_diff: dict, top_k_ratio: float = 0.15, quantize_int8: bool = True
) -> bytes:
    """
    Applies Top-K gradient sparsification and symmetric INT8 quantization,
    then packs into a compact binary stream via zlib.
    """
    packed_layers = {}

    for name, tensor in state_diff.items():
        arr = tensor.detach().cpu().numpy().astype(np.float32)
        flat = arr.flatten()
        numel = flat.size

        if top_k_ratio < 1.0 and numel > 10:
            k = max(1, int(numel * top_k_ratio))
            idx = np.argpartition(np.abs(flat), -k)[-k:]
            vals = flat[idx]
        else:
            idx = None
            vals = flat

        if quantize_int8:
            max_val = float(np.max(np.abs(vals))) if vals.size > 0 else 0.0
            scale = max_val / 127.0 if max_val > 1e-12 else 1.0
            q_vals = np.clip(np.round(vals / scale), -127, 127).astype(np.int8)
            packed_layers[name] = {
                "shape": arr.shape,
                "idx": idx.astype(np.uint16) if (idx is not None and numel < 65535) else idx,
                "vals": q_vals,
                "scale": scale,
                "quantized": True,
            }
        else:
            packed_layers[name] = {
                "shape": arr.shape,
                "idx": idx,
                "vals": vals.astype(np.float32),
                "scale": 1.0,
                "quantized": False,
            }

    raw_bytes = pickle.dumps(packed_layers, protocol=pickle.HIGHEST_PROTOCOL)
    return zlib.compress(raw_bytes, level=6)


def decompress_gradients(blob: bytes) -> dict:
    """Reconstructs float32 state_dict delta tensors from compressed binary payload."""
    packed_layers = pickle.loads(zlib.decompress(blob))
    reconstructed = {}

    for name, info in packed_layers.items():
        vals = info["vals"].astype(np.float32)
        if info["quantized"]:
            vals = vals * info["scale"]

        if info["idx"] is not None:
            flat = np.zeros(int(np.prod(info["shape"])), dtype=np.float32)
            flat[info["idx"].astype(np.int64)] = vals
            arr = flat.reshape(info["shape"])
        else:
            arr = vals.reshape(info["shape"])

        reconstructed[name] = torch.from_numpy(arr)

    return reconstructed


def serialize_raw_gradients(state_diff: dict) -> bytes:
    """Baseline uncompressed Float32 serialization."""
    raw = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in state_diff.items()}
    return pickle.dumps(raw, protocol=pickle.HIGHEST_PROTOCOL)


def profile_iot_radio(
    total_wire_bytes: int,
    mtu_bytes: int = 127,
    header_overhead: int = 25,
    bitrate_kbps: float = 250.0,
    tx_power_mw: float = 57.4,
    packet_loss_rate: float = 0.03,
) -> dict:
    """
    Models IEEE 802.15.4 / 6LoWPAN frame fragmentation and radio transmission energy.
    Default specs reflect CC2420 / nRF52840 2.4 GHz IoT transceivers (250 kbps, 127B MTU).
    """
    usable_payload_per_frame = max(1, mtu_bytes - header_overhead)
    base_fragments = math.ceil(total_wire_bytes / usable_payload_per_frame)

    # Expected retransmissions under wireless frame loss
    expected_fragments = base_fragments / max(0.1, (1.0 - packet_loss_rate))
    total_air_bytes = expected_fragments * mtu_bytes

    tx_time_sec = (total_air_bytes * 8.0) / (bitrate_kbps * 1000.0)
    energy_mj = tx_power_mw * tx_time_sec  # mW * s = mJ

    return {
        "mtu_fragments": base_fragments,
        "expected_frames_with_loss": round(expected_fragments, 2),
        "air_latency_ms": round(tx_time_sec * 1000.0, 2),
        "radio_energy_mj": round(energy_mj, 3),
    }
