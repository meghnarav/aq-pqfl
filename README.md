# AQ-PQFL: Adaptive, Quantized Post-Quantum Federated Learning

**AQ-PQFL** (Adaptive, Quantized Post-Quantum Federated Learning) is a prototype benchmark evaluating post-quantum cryptography for resource-constrained IoT federated learning. It pairs **NIST FIPS 203 (ML-KEM-768)** key encapsulation and ephemeral session caching with **Top-K gradient sparsification** and **symmetric INT8 quantization** to curb post-quantum wire overhead, 127-byte IEEE 802.15.4 / 6LoWPAN fragmentation, and radio energy consumption.

## Benchmark Results

![Benchmark Results](benchmark_results.png)

| Architecture | Final Accuracy (%) | Total Wire Data (KB) | Total 127B MTU Fragments | Total Radio Energy (mJ) |
| --- | ---: | ---: | ---: | ---: |
| Classical ECDH + Float32 (Quantum-Vulnerable) | 100.00% | 1121.95 KB | 11280 fragments | 2712.75 mJ |
| Naive Per-Round ML-KEM-768 + Float32 | 100.00% | 1380.70 KB | 13920 fragments | 3347.70 mJ |
| Proposed AQ-PQFL (Cached ML-KEM + Top-K + INT8) | 100.00% | 250.30 KB | 2568 fragments | 617.49 mJ |

## Project Structure
- `pqc_crypto.py` — NIST FIPS 203 (`ML-KEM-512`/`768`) key encapsulation via `liboqs`, ephemeral session caching (`AES-256-GCM`), and classical `X25519` baseline.
- `compression.py` — Top-K gradient sparsification, symmetric `INT8` quantization, and 127-byte IEEE 802.15.4 / 6LoWPAN MTU radio energy profiler.
- `model_and_data.py` — Lightweight edge IoT classifier (`EdgeIoTClassifier`) and non-IID federated telemetry generator.
- `run_benchmark.py` — End-to-end simulation comparing Classical ECDH, Naive Per-Round PQC, and Proposed `AQ-PQFL`.

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_benchmark.py
```
