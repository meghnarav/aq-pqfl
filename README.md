# AQ-PQFL: Adaptive, Quantized Post-Quantum Federated Learning

**AQ-PQFL** (Adaptive, Quantized Post-Quantum Federated Learning) is a prototype benchmark evaluating post-quantum cryptography for resource-constrained IoT federated learning. It pairs **NIST FIPS 203 (ML-KEM-768)** key encapsulation and ephemeral session caching with **Top-K gradient sparsification** and **symmetric INT8 quantization** to curb post-quantum wire overhead, 127-byte IEEE 802.15.4 / 6LoWPAN fragmentation, and radio energy consumption.

## Benchmark Results

Non-IID **MNIST** (`Dirichlet α=0.5`, 8 clients, 15 rounds, 8,000 stratified train / 10,000 test samples, mean TV distance from uniform `0.511`, dominant class share `24.3%–57.7%`):

![Benchmark Results](benchmark_results.png)

| Architecture | Final Accuracy (%) | Total Wire Data (KB) | Total 127B MTU Fragments | Total Radio Energy (mJ) |
| --- | ---: | ---: | ---: | ---: |
| Classical ECDH + Float32 (Quantum-Vulnerable) | 89.27% | 24732.19 KB | 248400 fragments | 59737.35 mJ |
| Naive Per-Round ML-KEM-768 + Float32 | 89.27% | 24990.94 KB | 250920 fragments | 60343.35 mJ |
| Proposed AQ-PQFL (Cached ML-KEM + Top-K + INT8) | 89.46% | 3484.35 KB | 35036 fragments | 8425.76 mJ |

## Project Structure
- `pqc_crypto.py` — NIST FIPS 203 (`ML-KEM-512`/`768`) key encapsulation via `liboqs`, ephemeral session caching (`AES-256-GCM`), and classical `X25519` baseline.
- `compression.py` — Top-K gradient sparsification, symmetric `INT8` quantization, and 127-byte IEEE 802.15.4 / 6LoWPAN MTU radio energy profiler.
- `model_and_data.py` — Compact `MNISTClassifier` and `EdgeIoTClassifier` models, Dirichlet non-IID partitioning (`dirichlet_partition`), per-client heterogeneity summaries, and `mnist` / `synthetic` dataset loaders.
- `run_benchmark.py` — CLI benchmark comparing Classical ECDH, Naive Per-Round PQC, and Proposed `AQ-PQFL` with sample-weighted FedAvg aggregation.

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_benchmark.py
```

### CLI Options

```bash
# Default: non-IID MNIST with Dirichlet alpha=0.5
python run_benchmark.py --dataset mnist --alpha 0.5 --rounds 15 --clients 8

# Stronger non-IID skew (smaller alpha = more heterogeneous client splits)
python run_benchmark.py --dataset mnist --alpha 0.1 --rounds 20 --clients 10

# Quick sanity check using the synthetic IoT telemetry dataset
python run_benchmark.py --dataset synthetic --alpha 0.5 --rounds 15 --clients 8
```

| Flag | Default | Description |
| --- | --- | --- |
| `--dataset` | `mnist` | Dataset choice: `mnist` (auto-downloaded to `data/`) or `synthetic` |
| `--alpha` | `0.5` | Dirichlet concentration parameter controlling non-IID label skew |
| `--rounds` | `15` | Number of federated communication rounds |
| `--clients` | `8` | Number of federated clients |
