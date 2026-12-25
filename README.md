# AQ-PQFL: Post-Quantum Federated Learning Byte-Budget Measurement Study

**AQ-PQFL** is an experimental **byte-budget measurement study** of post-quantum cryptography in federated learning (FL). It pairs **NIST FIPS 203 (`ML-KEM-768`)** key encapsulation with HKDF-SHA256, **NIST FIPS 204 (`ML-DSA-65`)** update signatures over authenticated `header || nonce || ciphertext` envelopes (bound as AEAD AAD with replay protection), and **sorted-delta Top-K sparsification + symmetric INT8 quantization + `zlib`**.

## Key Findings (Honest Summary)
- **Downlink model broadcasts and `ML-DSA-65` signatures dominate total traffic—not `ML-KEM-768` caching.** Across 15 rounds on non-IID MNIST, downlink `Float32+zlib` model broadcasts account for **92.2%** of bidirectional wire traffic (`22,806 KB` of `24,745 KB`), and `ML-DSA-65` signatures (`387.8 KB`) are **7.3× larger** than cached `ML-KEM-768` handshakes (`53.3 KB`).
- **Sorted-delta Top-K + INT8 strongly shrinks uplink updates.** Encoding sorted Top-K indices as LEB128 delta varints reduces average uplink payload from **`148.80 KB`** (`Float32+zlib`) to **`12.34 KB`** (**-91.7%**), clearly outperforming dense `INT8+zlib` (`29.00 KB`).
- **No accuracy gain claim.** Across 3 seeds (`42, 123, 2026`), AQ-PQFL averages **`88.72 ± 0.85%`** vs. **`89.19 ± 0.43%`** for `Float32+zlib` (a slight `-0.47%` mean accuracy trade-off from compression).
- **`K=5` is a security policy choice, not a mathematical optimum.** Rekeying every 5 rounds bounds key-compromise exposure to 5 rounds at **`0.22%`** of total bidirectional traffic (`2.73%` of uplink in the 20-round sweep), vs. `1.07%` for per-round rekeying (`K=1`) and unbounded exposure for `static`.

## 1. Multi-Seed Core Benchmark (Apples-to-Apples)

Non-IID **MNIST** (`Dirichlet α=0.5`, 8 clients, 15 rounds, **3 seeds: `42, 123, 2026`**). All baselines use `zlib` compression, `ML-DSA-65` signatures, and exact bidirectional accounting via [accounting.py](accounting.py):

![Benchmark Results](benchmark_results.png)

| Architecture | Accuracy (mean ± SD) | Uplink (KB) | Downlink (KB) | KEM HS (KB) | DSA Sig (KB) | AEAD+Hdr (KB) | Total Wire (KB) | Energy (mJ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical ECDH + Float32+zlib + ML-DSA-65 | 89.19 ± 0.43% | 17835.06 | 22837.56 | 7.50 | 387.77 | 3.28 | 41071.17 | 99173.02 |
| Naive Per-Round ML-KEM-768 + Float32+zlib + ML-DSA-65 | 89.19 ± 0.43% | 17835.06 | 22837.56 | 266.25 | 387.77 | 13.36 | 41340.00 | 99821.78 |
| **AQ-PQFL (Cached ML-KEM K=5 + Top-K + INT8 + zlib + ML-DSA-65)** | **88.72 ± 0.85%** | **1484.10** | **22806.07** | **53.25** | **387.77** | **13.36** | **24744.56** | **59756.29** |

## 2. Sorted-Delta Compression Ablation & Host-CPU AEAD Benchmark

All four variants use `zlib` compression, cached `ML-KEM-768` (`K=5`), `ML-DSA-65` signatures, and identical downlink accounting (seed `42`, 8 clients, 15 rounds):

![Compression Ablation and Cipher Comparison](ablation_results.png)

| Variant | Acc (%) | Avg Uplink (KB) | Uplink Cut | Uplink (KB) | Downlink (KB) | KEM (KB) | DSA (KB) | AEAD (KB) | Total Wire (KB) | Energy (mJ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Float32 + zlib (Baseline) | 89.27% | 148.80 | 0.00% | 17855.55 | 22838.83 | 53.25 | 387.77 | 13.36 | 41148.76 | 99361.09 |
| Top-K only (sorted-delta) | 89.40% | 40.35 | 72.88% | 4841.98 | 22801.86 | 53.25 | 387.77 | 13.36 | 28098.22 | 67852.55 |
| INT8 only (dense) | 89.30% | 29.00 | 80.51% | 3479.66 | 22840.22 | 53.25 | 387.77 | 13.36 | 26774.26 | 64656.47 |
| **Top-K + INT8 (AQ-PQFL)** | **89.46%** | **12.34** | **91.71%** | **1480.56** | **22800.97** | **53.25** | **387.77** | **13.36** | **24735.92** | **59735.11** |

AEAD cipher micro-benchmark (120 sorted-delta `Top-K + INT8` payloads × 20 repeats):

| Cipher | Overhead / Msg (B) | Avg Encrypt (ms) | Avg Decrypt (ms) | Encrypt (MB/s) | Decrypt (MB/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AES-256-GCM | 28 | 0.0044 | 0.0046 | 2763.3 | 2614.4 |
| ChaCha20-Poly1305 | 28 | 0.0181 | 0.0146 | 665.3 | 825.8 |

> **Hardware caveat:** `AES-256-GCM` vs. `ChaCha20-Poly1305` throughput was measured on Apple Silicon (host CPU with hardware AES acceleration). These numbers do **not** represent constrained microcontrollers (e.g., Cortex-M0+/M4 without AES instructions), where constant-time software `ChaCha20-Poly1305` is commonly preferred.

## 3. Key-Rotation Policy Sweep (`ML-KEM-768`)

Non-IID **MNIST** (`α=0.5`, 8 clients, 20 rounds, final accuracy `89.83%`). `K=5` is selected as a **security policy choice** limiting any compromised session key's exposure to 5 rounds (`2.73%` of uplink, `0.22%` of total bidirectional traffic). Note that `ML-DSA-65` signatures (`517.03 KB`) exceed `K=5` `ML-KEM-768` handshakes (`71.00 KB`) by **7.3×**, and downlink model broadcasts (`30,417.68 KB`) represent **92.1%** of total traffic:

![Key-Rotation Policy Sweep](rotation_sweep.png)

| K | Exposure (rounds) | HS | Uplink (KB) | Downlink (KB) | KEM (KB) | DSA (KB) | AEAD (KB) | Total (KB) | KEM % Up | KEM % Total | Energy (mJ) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 160 | 1992.17 | 30417.68 | 355.00 | 517.03 | 17.81 | 33299.70 | 12.32% | 1.07% | 80414.69 |
| 2 | 2 | 80 | 1992.17 | 30417.68 | 177.50 | 517.03 | 17.81 | 33122.20 | 6.56% | 0.54% | 79987.11 |
| **5 (policy)** | **5** | **32** | **1992.17** | **30417.68** | **71.00** | **517.03** | **17.81** | **33015.70** | **2.73%** | **0.22%** | **79730.03** |
| 10 | 10 | 16 | 1992.17 | 30417.68 | 35.50 | 517.03 | 17.81 | 32980.20 | 1.39% | 0.11% | 79644.42 |
| 20 | 20 | 8 | 1992.17 | 30417.68 | 17.75 | 517.03 | 17.81 | 32962.45 | 0.70% | 0.05% | 79601.86 |
| static | ∞ (20+) | 8 | 1992.17 | 30417.68 | 17.75 | 517.03 | 17.81 | 32962.45 | 0.70% | 0.05% | 79601.86 |

## 4. Normal vs. Attack Evaluation (`ML-DSA-65`)

Both architectures use `zlib` compression and identical downlink accounting (seed `42`, 8 benign clients + 1 rogue attacker injecting `-5×` sign-flipped gradient poisoning every round for 15 rounds):

![Normal vs. Attack Comparison](attack_comparison.png)

| Scenario | Architecture | Acc (%) | Rej / Att | Uplink (KB) | Downlink (KB) | KEM (KB) | DSA (KB) | AEAD (KB) | Total (KB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | Classical / Unauth FL (`X25519 + Float32+zlib`) | 89.27% | 0/0 | 17855.55 | 22838.83 | 7.50 | 0.00 | 3.28 | 40705.16 |
| normal | AQ-PQFL (`ML-KEM-768 + ML-DSA-65 + Top-K + INT8 + zlib`) | 89.46% | 0/0 | 1480.56 | 22800.97 | 53.25 | 387.77 | 13.36 | 24735.92 |
| attack | Classical / Unauth FL (`X25519 + Float32+zlib`) | 73.55% | 0/15 | 20638.47 | 22811.35 | 8.44 | 0.00 | 3.69 | 43461.95 |
| **attack** | **AQ-PQFL (`ML-KEM-768 + ML-DSA-65 + Top-K + INT8 + zlib`)** | **89.46%** | **15/15** | **1668.93** | **22800.97** | **59.91** | **436.25** | **15.03** | **24981.08** |

## 5. Loopback CoAP/UDP Transport Benchmark (`aiocoap`)

Real encrypted and `ML-DSA-65`-signed updates (both `zlib`-compressed) transmitted over an in-process `aiocoap` IPv6 UDP loopback server/client. The 127B sizing splits payloads into **102-byte application-layer chunks** (`127B - 25B` model) **before** actual CoAP, UDP, and IPv6 headers added on the wire. All updates passed SHA-256 reassembly verification (`4/4`):

![Constrained Transport Benchmark](transport_results.png)

| Architecture | Verified | 102B Chunks | Mean (ms) | Throughput (KB/s) | Uplink (KB) | Downlink (KB) | KEM (KB) | DSA (KB) | AEAD (KB) | Total (KB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Float32+zlib (`X25519 + ML-DSA-65`) | 4/4 | 6523 | 836.33 | 194.17 | 636.51 | 752.17 | 0.25 | 12.93 | 0.11 | 1401.97 |
| **AQ-PQFL (`ML-KEM + Top-K + INT8 + ML-DSA-65`)** | **4/4** | **593** | **75.78** | **194.30** | **45.53** | **752.17** | **8.88** | **12.93** | **0.45** | **819.95** |

AQ-PQFL reduces real loopback uplink latency by **90.9%** and 102B app-layer chunk count by **90.9%**.

## 6. Hardened Flower (`flwr`) Simulation & Security Fixes

- **No `pickle` (`compression.py`):** Replaced with strict versioned binary encoding (`AQFL`/`AQFR`), sorted-delta LEB128 varint sparse indices, bounded streaming `zlib` decompression, unique in-bounds index checks, finite-value enforcement, and `expected_shapes` validation.
- **HKDF-SHA256, AAD, & Replay Protection (`pqc_crypto.py`):** Derives session keys via HKDF-SHA256 bound to `version`, `kem_alg`, and `key_epoch`; binds `PacketHeader` as AEAD AAD; signs `header || nonce || ciphertext` with `ML-DSA-65`; rejects duplicate `(client_id, round, key_epoch, nonce)` tuples.
- **Hardened Flower Server (`run_flower_sim.py`):** Pre-provisioned in-memory trusted `ML-DSA-65` public-key registry, `cid` derived from verified signatures, uniform aggregation weights (immune to inflated `num_examples`), safe handling of zero-valid-update rounds, and no plaintext keys written to disk.

## Project Structure
- `accounting.py` — Shared `ByteLedger` and `account_round_bytes(...)` conservation helper.
- `compression.py` — Sorted-delta Top-K sparsification, symmetric `INT8` quantization, strict non-pickle binary format, and 127B radio energy model.
- `pqc_crypto.py` — `ML-KEM-768` + HKDF-SHA256, authenticated `PacketHeader` AAD, replay protection cache, `ML-DSA-65` signing/verification, and `X25519` baseline.
- `model_and_data.py` — `MNISTClassifier`, `EdgeIoTClassifier`, Dirichlet non-IID partitioning, and dataset loaders.
- `run_benchmark.py` — Multi-seed apples-to-apples byte-budget benchmark (`--seeds 42,123,2026`).
- `run_ablation.py` — Sorted-delta compression ablation and host-CPU AEAD cipher benchmark.
- `run_rotation_sweep.py` — `ML-KEM-768` rotation policy sweep (`K ∈ {1, 2, 5, 10, 20, static}`).
- `run_attack_eval.py` — Normal vs. `-5×` sign-flip poisoning evaluation with `ML-DSA-65`.
- `run_transport_eval.py` — Loopback `aiocoap` CoAP/UDP 102B app-layer chunked transport benchmark.
- `run_flower_sim.py` — Hardened Flower (`flwr`) `ServerApp`/`ClientApp` simulation.
- `tests/test_security.py` — 16 security and byte-conservation regression tests.

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_security.py" -v
python run_benchmark.py --dataset mnist --alpha 0.5 --rounds 15 --clients 8 --seeds 42,123,2026
python run_ablation.py
python run_rotation_sweep.py
python run_attack_eval.py --mode both
python run_transport_eval.py
python run_flower_sim.py
```

## Running with Docker / OrbStack

The [Dockerfile](Dockerfile) uses a multi-stage `python:3.11-slim` build that compiles `liboqs 0.17.0` from source and installs [requirements.txt](requirements.txt). [docker-compose.yml](docker-compose.yml) runs the suite cleanly and includes an optional `eclipse-mosquitto:2` broker profile for MQTT QoS 1 transport benchmarking over a real container bridge network.

```bash
# Build image and run the 16 security & byte-conservation tests
docker compose run --rm aq-pqfl

# Run any benchmark inside the container (outputs persist to the host directory)
docker compose run --rm aq-pqfl python run_benchmark.py --dataset mnist --alpha 0.5 --rounds 15 --clients 8 --seeds 42,123,2026
docker compose run --rm aq-pqfl python run_ablation.py
docker compose run --rm aq-pqfl python run_rotation_sweep.py
docker compose run --rm aq-pqfl python run_attack_eval.py --mode both

# Run MQTT QoS 1 transport benchmark against an Eclipse Mosquitto container
docker compose --profile mqtt up --abort-on-container-exit --exit-code-from mqtt-eval
docker compose --profile mqtt down
```

