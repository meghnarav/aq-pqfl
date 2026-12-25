"""
Model Gradient Compression (Sorted-Delta Top-K Sparsification + INT8 Quantization)
and Constrained IoT Network MTU / Radio Energy Profiler.

Uses a strict, versioned binary format (`struct` + raw little-endian NumPy bytes
and unsigned LEB128 delta-encoded sorted indices, with optional `zlib` compression
and hard decompression limits). No `pickle`.
"""

import math
import struct
import zlib
import numpy as np
import torch


MAGIC_COMPRESSED = b"AQFL"
MAGIC_RAW = b"AQFR"
FORMAT_VERSION = 1

FLAG_QUANTIZED = 1 << 0
FLAG_SPARSE = 1 << 1
FLAG_IDX_UINT16 = 1 << 2
FLAG_IDX_DELTA_VARINT = 1 << 3

# Security bounds to prevent decompression bombs and malformed allocations.
MAX_COMPRESSED_BYTES = 2 * 1024 * 1024       # 2 MiB max input blob
MAX_DECOMPRESSED_BYTES = 8 * 1024 * 1024     # 8 MiB hard decompressed cap
MAX_LAYERS = 256
MAX_NAME_LEN = 256
MAX_NDIM = 8
MAX_ELEMENTS_PER_LAYER = 2_000_000


def _encode_varint_deltas(sorted_idx: np.ndarray) -> bytes:
    """Encodes strictly increasing non-negative indices as delta unsigned LEB128 varints."""
    if sorted_idx.size == 0:
        return b""
    deltas = np.empty(sorted_idx.size, dtype=np.int64)
    deltas[0] = int(sorted_idx[0])
    if sorted_idx.size > 1:
        deltas[1:] = np.diff(sorted_idx)
        if np.any(deltas[1:] <= 0):
            raise ValueError("Sparse indices must be strictly increasing for delta encoding")

    out = bytearray()
    for val in deltas.tolist():
        if val < 0:
            raise ValueError("Negative index delta")
        while True:
            byte = val & 0x7F
            val >>= 7
            if val:
                out.append(byte | 0x80)
            else:
                out.append(byte)
                break
    return bytes(out)


def _decode_varint_deltas(buf: bytes, offset: int, count: int, numel: int) -> tuple[np.ndarray, int]:
    """Decodes `count` LEB128 index deltas with strict monotonicity and bounds checks."""
    indices = np.empty(count, dtype=np.int64)
    buf_len = len(buf)
    prev = -1

    for i in range(count):
        val = 0
        shift = 0
        while True:
            if offset >= buf_len:
                raise ValueError("Truncated varint index stream")
            byte = buf[offset]
            offset += 1
            val |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                break
            shift += 7
            if shift > 35:
                raise ValueError("Varint index delta overflow")

        if i == 0:
            idx = val
        else:
            if val == 0:
                raise ValueError("Duplicate sparse index detected (zero delta)")
            idx = prev + val

        if idx < 0 or idx >= numel:
            raise ValueError(f"Out-of-bounds sparse index {idx} (numel={numel})")
        indices[i] = idx
        prev = idx

    return indices, offset


def _encode_layers_binary(
    state_diff: dict,
    top_k_ratio: float = 0.15,
    quantize_int8: bool = True,
    magic: bytes = MAGIC_COMPRESSED,
) -> bytes:
    """Encodes a state_dict delta into a strict, non-pickle binary stream."""
    if not isinstance(state_diff, dict) or len(state_diff) > MAX_LAYERS:
        raise ValueError(f"state_diff must be a dict with <= {MAX_LAYERS} layers")

    parts = [struct.pack("!4sBH", magic, FORMAT_VERSION, len(state_diff))]

    for name, tensor in state_diff.items():
        if not isinstance(name, str):
            raise ValueError("Layer name must be a string")
        name_bytes = name.encode("utf-8")
        if len(name_bytes) > MAX_NAME_LEN:
            raise ValueError(f"Layer name exceeds {MAX_NAME_LEN} bytes: {name}")

        arr = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Layer '{name}' contains non-finite values (NaN/Inf)")
        if arr.ndim < 1 or arr.ndim > MAX_NDIM:
            raise ValueError(f"Layer '{name}' has unsupported ndim={arr.ndim}")

        flat = arr.reshape(-1)
        numel = int(flat.size)
        if numel > MAX_ELEMENTS_PER_LAYER:
            raise ValueError(f"Layer '{name}' exceeds max element limit ({numel})")

        flags = 0
        if top_k_ratio < 1.0 and numel > 10:
            k = max(1, int(numel * top_k_ratio))
            idx = np.sort(np.argpartition(np.abs(flat), -k)[-k:].astype(np.int64))
            vals = flat[idx]
            flags |= FLAG_SPARSE | FLAG_IDX_DELTA_VARINT
            idx_bytes = _encode_varint_deltas(idx)
            nnz = int(vals.size)
        else:
            idx_bytes = b""
            vals = flat
            nnz = numel

        if quantize_int8:
            flags |= FLAG_QUANTIZED
            max_val = float(np.max(np.abs(vals))) if vals.size > 0 else 0.0
            scale = max_val / 127.0 if max_val > 1e-12 else 1.0
            q_vals = np.clip(np.round(vals / scale), -127, 127).astype("<i1")
            val_bytes = q_vals.tobytes()
        else:
            scale = 1.0
            val_bytes = np.asarray(vals, dtype="<f4").tobytes()

        parts.append(struct.pack("!H", len(name_bytes)))
        parts.append(name_bytes)
        parts.append(struct.pack("!BB", flags, arr.ndim))
        parts.append(struct.pack(f"!{arr.ndim}I", *arr.shape))
        parts.append(struct.pack("!fI", float(scale), nnz))
        if idx_bytes:
            parts.append(idx_bytes)
        parts.append(val_bytes)

    return b"".join(parts)


def compress_gradients(
    state_diff: dict, top_k_ratio: float = 0.15, quantize_int8: bool = True
) -> bytes:
    """
    Applies sorted-delta Top-K gradient sparsification and/or symmetric INT8
    quantization, then packs into a strict binary stream compressed with zlib.
    """
    raw_bytes = _encode_layers_binary(
        state_diff,
        top_k_ratio=top_k_ratio,
        quantize_int8=quantize_int8,
        magic=MAGIC_COMPRESSED,
    )
    return zlib.compress(raw_bytes, level=6)


def serialize_raw_gradients(state_diff: dict) -> bytes:
    """Uncompressed Float32 serialization using the strict binary format."""
    return _encode_layers_binary(
        state_diff,
        top_k_ratio=1.0,
        quantize_int8=False,
        magic=MAGIC_RAW,
    )


def _read_exact(buf: bytes, offset: int, size: int, label: str) -> tuple[bytes, int]:
    if size < 0 or offset + size > len(buf):
        raise ValueError(f"Truncated binary payload while reading {label}")
    return buf[offset : offset + size], offset + size


def _safe_decompress(
    blob: bytes,
    max_compressed_bytes: int,
    max_decompressed_bytes: int,
) -> tuple[bytes, bytes]:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("Payload must be bytes or bytearray")
    blob = bytes(blob)
    if len(blob) < 7:
        raise ValueError("Payload too short to contain AQ-PQFL header")
    if len(blob) > max_compressed_bytes:
        raise ValueError(
            f"Compressed payload size {len(blob)} exceeds limit {max_compressed_bytes}"
        )

    if blob[:4] == MAGIC_RAW:
        if len(blob) > max_decompressed_bytes:
            raise ValueError(
                f"Raw payload size {len(blob)} exceeds limit {max_decompressed_bytes}"
            )
        return blob, MAGIC_RAW

    decomp = zlib.decompressobj()
    try:
        raw = decomp.decompress(blob, max_length=max_decompressed_bytes + 1)
        if len(raw) > max_decompressed_bytes or decomp.unconsumed_tail:
            raise ValueError(
                f"Decompressed payload exceeds hard limit {max_decompressed_bytes} bytes"
            )
        tail = decomp.flush(max_decompressed_bytes + 1 - len(raw))
        raw += tail
        if len(raw) > max_decompressed_bytes or not decomp.eof:
            raise ValueError(
                f"Decompressed payload invalid or exceeds {max_decompressed_bytes} bytes"
            )
    except zlib.error as exc:
        raise ValueError(f"Invalid compressed gradient stream: {exc}") from exc

    if len(raw) < 7 or raw[:4] != MAGIC_COMPRESSED:
        raise ValueError("Invalid payload magic (expected AQFL binary format)")
    return raw, MAGIC_COMPRESSED


def decompress_gradients(
    blob: bytes,
    *,
    max_compressed_bytes: int = MAX_COMPRESSED_BYTES,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_BYTES,
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
) -> dict:
    """
    Safely reconstructs float32 state_dict delta tensors from the strict binary
    payload (zlib-compressed `AQFL` or raw `AQFR`). Raises ValueError on any
    crafted, pickle, oversized, non-finite, out-of-bounds, duplicate, or malformed input.
    """
    raw, expected_magic = _safe_decompress(blob, max_compressed_bytes, max_decompressed_bytes)

    hdr_bytes, offset = _read_exact(raw, 0, 7, "header")
    magic, version, num_layers = struct.unpack("!4sBH", hdr_bytes)
    if magic != expected_magic:
        raise ValueError("Payload magic mismatch")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported format version: {version}")
    if num_layers > MAX_LAYERS:
        raise ValueError(f"Layer count {num_layers} exceeds limit {MAX_LAYERS}")

    known_flags = FLAG_QUANTIZED | FLAG_SPARSE | FLAG_IDX_UINT16 | FLAG_IDX_DELTA_VARINT
    reconstructed: dict[str, torch.Tensor] = {}

    for _ in range(num_layers):
        name_len_b, offset = _read_exact(raw, offset, 2, "layer name length")
        (name_len,) = struct.unpack("!H", name_len_b)
        if name_len == 0 or name_len > MAX_NAME_LEN:
            raise ValueError(f"Invalid layer name length: {name_len}")

        name_b, offset = _read_exact(raw, offset, name_len, "layer name")
        try:
            name = name_b.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Layer name is not valid UTF-8") from exc
        if name in reconstructed:
            raise ValueError(f"Duplicate layer name in payload: {name}")

        meta_b, offset = _read_exact(raw, offset, 2, "layer flags/ndim")
        flags, ndim = struct.unpack("!BB", meta_b)
        if flags & ~known_flags:
            raise ValueError(f"Unknown layer flags for '{name}': {flags:#x}")
        if ndim < 1 or ndim > MAX_NDIM:
            raise ValueError(f"Invalid ndim={ndim} for layer '{name}'")

        shape_b, offset = _read_exact(raw, offset, 4 * ndim, "layer shape")
        shape = struct.unpack(f"!{ndim}I", shape_b)
        numel = 1
        for dim in shape:
            if dim == 0 or dim > MAX_ELEMENTS_PER_LAYER:
                raise ValueError(f"Invalid dimension {dim} in shape {shape} for '{name}'")
            numel *= dim
            if numel > MAX_ELEMENTS_PER_LAYER:
                raise ValueError(f"Layer '{name}' exceeds max element limit ({numel})")

        if expected_shapes is not None:
            if name not in expected_shapes:
                raise ValueError(f"Unexpected layer '{name}' not in model schema")
            if tuple(expected_shapes[name]) != shape:
                raise ValueError(
                    f"Shape mismatch for '{name}': got {shape}, expected {expected_shapes[name]}"
                )

        scale_nnz_b, offset = _read_exact(raw, offset, 8, "scale/nnz")
        scale, nnz = struct.unpack("!fI", scale_nnz_b)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Invalid quantization scale for '{name}': {scale}")

        is_quantized = bool(flags & FLAG_QUANTIZED)
        is_sparse = bool(flags & FLAG_SPARSE)
        idx_is_u16 = bool(flags & FLAG_IDX_UINT16)
        idx_is_varint = bool(flags & FLAG_IDX_DELTA_VARINT)

        if is_sparse:
            if nnz == 0 or nnz > numel:
                raise ValueError(f"Invalid sparse nnz={nnz} for '{name}' (numel={numel})")
            if idx_is_varint and idx_is_u16:
                raise ValueError(f"Conflicting sparse index encoding flags in '{name}'")
            if idx_is_varint:
                idx, offset = _decode_varint_deltas(raw, offset, nnz, numel)
            else:
                if idx_is_u16 and numel > 65535:
                    raise ValueError(f"uint16 index flag invalid for numel={numel} in '{name}'")
                idx_dtype = np.dtype("<u2" if idx_is_u16 else "<u4")
                idx_b, offset = _read_exact(raw, offset, nnz * idx_dtype.itemsize, "sparse indices")
                idx = np.frombuffer(idx_b, dtype=idx_dtype).astype(np.int64)
                if np.any(idx >= numel):
                    raise ValueError(f"Out-of-bounds sparse index detected in layer '{name}'")
                if np.unique(idx).size != idx.size:
                    raise ValueError(f"Duplicate sparse indices detected in layer '{name}'")
        else:
            if idx_is_u16 or idx_is_varint:
                raise ValueError(f"Index width flag set on dense layer '{name}'")
            if nnz != numel:
                raise ValueError(f"Dense nnz={nnz} != numel={numel} for '{name}'")
            idx = None

        val_dtype = np.dtype("<i1" if is_quantized else "<f4")
        val_b, offset = _read_exact(raw, offset, nnz * val_dtype.itemsize, "tensor values")
        vals = np.frombuffer(val_b, dtype=val_dtype).astype(np.float32)

        if is_quantized:
            vals = vals * np.float32(scale)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Non-finite tensor values (NaN/Inf) detected in layer '{name}'")

        if idx is not None:
            flat = np.zeros(numel, dtype=np.float32)
            flat[idx] = vals
            arr = flat.reshape(shape)
        else:
            arr = vals.reshape(shape).copy()

        reconstructed[name] = torch.from_numpy(arr)

    if offset != len(raw):
        raise ValueError(f"Trailing unexpected bytes in payload ({len(raw) - offset} bytes)")

    if expected_shapes is not None and set(reconstructed.keys()) != set(expected_shapes.keys()):
        missing = sorted(set(expected_shapes.keys()) - set(reconstructed.keys()))
        raise ValueError(f"Payload missing expected layers: {missing}")

    return reconstructed


def profile_iot_radio(
    total_wire_bytes: int,
    mtu_bytes: int = 127,
    header_overhead: int = 25,
    bitrate_kbps: float = 250.0,
    tx_power_mw: float = 57.4,
    packet_loss_rate: float = 0.03,
) -> dict:
    """
    Models application-layer fragmentation (default 102B payload = 127B - 25B header)
    and simplified radio transmission energy (CC2420 / nRF52840-class 250 kbps transceiver).
    """
    usable_payload_per_frame = max(1, mtu_bytes - header_overhead)
    base_fragments = math.ceil(total_wire_bytes / usable_payload_per_frame)

    expected_fragments = base_fragments / max(0.1, (1.0 - packet_loss_rate))
    total_air_bytes = expected_fragments * mtu_bytes

    tx_time_sec = (total_air_bytes * 8.0) / (bitrate_kbps * 1000.0)
    energy_mj = tx_power_mw * tx_time_sec

    return {
        "mtu_fragments": base_fragments,
        "expected_frames_with_loss": round(expected_fragments, 2),
        "air_latency_ms": round(tx_time_sec * 1000.0, 2),
        "radio_energy_mj": round(energy_mj, 3),
    }
