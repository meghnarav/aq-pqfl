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

## Key-Rotation Interval Sweep (`ML-KEM-768`)

Sweeping session-key rotation interval `K ∈ {1, 2, 5, 10, 20, static}` on non-IID **MNIST** (`α=0.5`, 8 clients, 20 rounds, final accuracy `89.83%`). **`K=5`** sits at the Pareto elbow—cutting ML-KEM-768 handshake overhead by **80%** vs. per-round rekeying (`K=1`) while bounding key exposure to 5 rounds:

![Key-Rotation Interval Sweep](rotation_sweep.png)

| K | Exposure Window (rounds) | Handshakes | Handshake Data (KB) | Total Wire Data (KB) | MTU Fragments (127B) | Radio Energy (mJ) | Crypto Overhead (%) | Handshake Share (%) | Total Crypto Time (ms) | Elbow |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 160 | 355.00 | 4935.00 | 49626 | 11934.45 | 7.28% | 7.19% | 17.51 | no |
| 2 | 2 | 80 | 177.50 | 4757.50 | 47847 | 11506.64 | 3.82% | 3.73% | 8.16 | no |
| **5** | **5** | **32** | **71.00** | **4651.00** | **46771** | **11247.89** | **1.62%** | **1.53%** | **4.23** | **yes** |
| 10 | 10 | 16 | 35.50 | 4615.50 | 46417 | 11162.76 | 0.86% | 0.77% | 2.98 | no |
| 20 | 20 | 8 | 17.75 | 4597.75 | 46239 | 11119.96 | 0.48% | 0.39% | 2.41 | no |
| static | ∞ (20+) | 8 | 17.75 | 4597.75 | 46239 | 11119.96 | 0.48% | 0.39% | 2.35 | no |

## Normal vs. Attack Security Evaluation (`ML-DSA-65`)

Evaluated on non-IID **MNIST** (`α=0.5`, 8 benign clients + 1 rogue attacker injecting `-5×` sign-flipped gradient updates every round for 15 rounds). Unauthenticated classical FL degrades by `-15.72%`, while **AQ-PQFL** authenticated with native `liboqs` **NIST FIPS 204 (`ML-DSA-65`)** rejects **15/15** rogue updates with **`0.00%`** accuracy drop and cuts eavesdropped wire ciphertext by **84.3%**:

![Normal vs. Attack Comparison](attack_comparison.png)

| Scenario | Architecture | Final Accuracy (%) | Acc Delta vs Normal | Malicious Rejected | Malicious Accepted | Rejection Rate | Eavesdropped (KB) | ML-DSA-65 Overhead (KB) | Total Energy (mJ) | Crypto Time (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | Classical / Unauth FL (`X25519 + Float32`) | 89.27% | 0.00% | 0/0 | 0 | 0.0% | 24732.19 | 0.00 | 59737.32 | 31.75 |
| normal | AQ-PQFL (`ML-KEM-768 + ML-DSA-65 + Top-K + INT8`) | 89.46% | 0.00% | 0/0 | 0 | 0.0% | 3872.12 | 387.77 | 9362.68 | 67.83 |
| attack | Classical / Unauth FL (`X25519 + Float32`) | 73.55% | -15.72% | 0/15 | 15 | 0.0% | 27823.71 | 0.00 | 67204.49 | 25.09 |
| **attack** | **AQ-PQFL (`ML-KEM-768 + ML-DSA-65 + Top-K + INT8`)** | **89.46%** | **0.00%** | **15/15** | **0** | **100.0%** | **4359.93** | **436.25** | **10542.52** | **73.90** |

## Project Structure
- `pqc_crypto.py` — NIST FIPS 203 (`ML-KEM-512`/`768`) key encapsulation, ephemeral/static session caching (`AES-256-GCM`), NIST FIPS 204 (`ML-DSA-65`) signing/verification via `liboqs`, and classical `X25519` baseline.
- `compression.py` — Top-K gradient sparsification, symmetric `INT8` quantization, and 127-byte IEEE 802.15.4 / 6LoWPAN MTU radio energy profiler.
- `model_and_data.py` — Compact `MNISTClassifier` and `EdgeIoTClassifier` models, Dirichlet non-IID partitioning (`dirichlet_partition`), per-client heterogeneity summaries, and `mnist` / `synthetic` dataset loaders.
- `run_benchmark.py` — CLI benchmark comparing Classical ECDH, Naive Per-Round PQC, and Proposed `AQ-PQFL` with sample-weighted FedAvg aggregation.
- `run_rotation_sweep.py` — Key-rotation interval sweep (`K in [1, 2, 5, 10, 20, "static"]`) generating `rotation_sweep.csv` and `rotation_sweep.png`.
- `run_attack_eval.py` — Normal vs. sign-flip poisoning attack evaluation with `ML-DSA-65` authentication generating `attack_comparison.csv` and `attack_comparison.png`.

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_benchmark.py
python run_rotation_sweep.py
python run_attack_eval.py --mode both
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
