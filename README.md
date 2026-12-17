# AQ-PQFL: Adaptive, Quantized Post-Quantum Federated Learning Prototype

## Project Structure
- `pqc_crypto.py` — NIST FIPS 203 (`ML-KEM-512`/`768`) key encapsulation via `liboqs`, ephemeral session caching (`AES-256-GCM`), and classical `X25519` baseline.
- `compression.py` — Top-K gradient sparsification, symmetric `INT8` quantization, and 127-byte IEEE 802.15.4 / 6LoWPAN MTU radio energy profiler.
- `model_and_data.py` — Lightweight edge IoT classifier (`EdgeIoTClassifier`) and non-IID federated telemetry generator.
- `run_benchmark.py` — End-to-end simulation comparing Classical ECDH, Naive Per-Round PQC, and Proposed `AQ-PQFL`.

## Quick Start (macOS `.venv`)
```bash
cd /Users/meghna/workspace/meghnarav/aq-pqfl-prototype
source .venv/bin/activate
python run_benchmark.py
```
