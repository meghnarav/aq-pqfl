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

## Compression Ablation & Symmetric Cipher Comparison

All four variants use cached `ML-KEM-768` (`K=5`) on non-IID **MNIST** (`α=0.5`, 8 clients, 15 rounds), paired with an AEAD cipher micro-benchmark across 120 real compressed AQ-PQFL payloads × 20 repeats:

![Compression Ablation and Cipher Comparison](ablation_results.png)

| Variant | Final Accuracy (%) | Total Wire Data (KB) | Reduction vs Float32 | Avg Update (KB) | 127B MTU Fragments | Radio Energy (mJ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Float32 (Baseline) | 89.27% | 24777.94 | 0.00% | 206.48 | 248808 | 59835.38 |
| Top-K only | 89.40% | 7131.78 | 71.22% | 59.43 | 71655 | 17232.19 |
| INT8 only | 89.30% | 3576.64 | 85.57% | 29.81 | 35968 | 8649.88 |
| **Top-K + INT8 (AQ-PQFL)** | **89.46%** | **3484.35** | **85.94%** | **29.04** | **35036** | **8425.76** |

| Cipher | Key Bits | Overhead / Msg (B) | Avg Encrypt (ms) | Avg Decrypt (ms) | Encrypt (MB/s) | Decrypt (MB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AES-256-GCM** | 256 | 28 | 0.0083 | 0.0071 | 3348.1 | 3945.5 |
| ChaCha20-Poly1305 | 256 | 28 | 0.0274 | 0.0313 | 1017.0 | 890.5 |

`AES-256-GCM` leverages hardware crypto acceleration on modern ARM64/x86 gateways, while `ChaCha20-Poly1305` offers constant-time software performance for microcontrollers lacking dedicated AES hardware.

## Constrained Transport Benchmark (`aiocoap` CoAP/UDP)

Real encrypted updates chunked into 127-byte IEEE 802.15.4 / 6LoWPAN frames (`25B` header + `102B` payload) transmitted over an in-process `aiocoap` IPv6 UDP loopback server/client (auto-uses Mosquitto MQTT if running on `127.0.0.1:1883`). All updates passed server-side SHA-256 reassembly verification (`4/4`):

![Constrained Transport Benchmark](transport_results.png)

| Architecture | Transport | Verified | Data (KB) | 127B Fragments | Mean Latency (ms) | P95 Latency (ms) | Throughput (KB/s) | Sim Energy (mJ) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Float32 (Classical X25519) | CoAP/UDP (`aiocoap`) | 4/4 | 824.16 | 8276 | 2027.69 | 4175.13 | 101.61 | 1990.28 |
| **AQ-PQFL (`ML-KEM + Top-K + INT8`)** | CoAP/UDP (`aiocoap`) | **4/4** | **113.48** | **1142** | **501.57** | **819.72** | 56.56 | **274.64** |

AQ-PQFL cuts real loopback round-trip latency by **75.3%** and 127B UDP frame count by **86.2%**.

## Flower (`flwr`) Simulation Integration

End-to-end **AQ-PQFL** simulation running on Flower (`flwr 1.46.0` `ServerApp` / `ClientApp` with Ray) on non-IID **MNIST** (`α=0.5`, 6 clients, 8 rounds, `ML-KEM-768` rekeying at `K=5`, `ML-DSA-65` signature verification on every update, `Top-K + INT8` compression). Completed in **19.02s** with **48/48 (100%)** verified signatures:

| Round | Accuracy (%) | ML-DSA-65 Verified | ML-KEM-768 Handshakes | Wire Data (KB) | 127B Fragments | Radio Energy (mJ) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 51.57% | 6/6 | 6 | 201.80 | 2029 | 487.95 |
| 2 | 71.49% | 6/6 | 0 | 189.79 | 1908 | 458.85 |
| 3 | 80.34% | 6/6 | 0 | 191.63 | 1927 | 463.42 |
| 4 | 83.96% | 6/6 | 0 | 191.00 | 1920 | 461.74 |
| 5 | 86.03% | 6/6 | 0 | 191.17 | 1922 | 462.22 |
| 6 | 87.86% | 6/6 | 6 | 204.88 | 2060 | 495.40 |
| 7 | 87.97% | 6/6 | 0 | 191.84 | 1929 | 463.90 |
| **8** | **89.36%** | **6/6** | **0** | **190.19** | **1912** | **459.81** |

## Project Structure
- `pqc_crypto.py` — NIST FIPS 203 (`ML-KEM-512`/`768`) key encapsulation, ephemeral/static session caching (`AES-256-GCM`), NIST FIPS 204 (`ML-DSA-65`) signing/verification via `liboqs`, and classical `X25519` baseline.
- `compression.py` — Top-K gradient sparsification, symmetric `INT8` quantization, and 127-byte IEEE 802.15.4 / 6LoWPAN MTU radio energy profiler.
- `model_and_data.py` — Compact `MNISTClassifier` and `EdgeIoTClassifier` models, Dirichlet non-IID partitioning (`dirichlet_partition`), per-client heterogeneity summaries, and `mnist` / `synthetic` dataset loaders.
- `run_benchmark.py` — CLI benchmark comparing Classical ECDH, Naive Per-Round PQC, and Proposed `AQ-PQFL` with sample-weighted FedAvg aggregation.
- `run_rotation_sweep.py` — Key-rotation interval sweep (`K in [1, 2, 5, 10, 20, "static"]`) generating `rotation_sweep.csv` and `rotation_sweep.png`.
- `run_attack_eval.py` — Normal vs. sign-flip poisoning attack evaluation with `ML-DSA-65` authentication generating `attack_comparison.csv` and `attack_comparison.png`.
- `run_ablation.py` — Compression ablation (`Float32`, `Top-K only`, `INT8 only`, `Top-K + INT8`) and `AES-256-GCM` vs. `ChaCha20-Poly1305` cipher benchmark generating `ablation_summary.csv`, `cipher_comparison.csv`, and `ablation_results.png`.
- `run_transport_eval.py` — Constrained 127B MTU transport benchmark over `aiocoap` CoAP/UDP loopback (or Mosquitto MQTT when available) generating `transport_summary.csv` and `transport_results.png`.
- `run_flower_sim.py` — Flower (`flwr`) `ServerApp`/`ClientApp` simulation integrating `ML-KEM-768` (`K=5`), `ML-DSA-65`, and `Top-K + INT8` compression (`flower_summary.csv`).

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_benchmark.py
python run_rotation_sweep.py
python run_attack_eval.py --mode both
python run_ablation.py
python run_transport_eval.py
python run_flower_sim.py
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
