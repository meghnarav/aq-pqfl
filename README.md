# AQ-PQFL: Post-Quantum Federated Learning Byte-Budget Measurement Study

**AQ-PQFL** is an experimental **byte-budget measurement study** of post-quantum cryptography in federated learning (FL). It pairs **NIST FIPS 203 (`ML-KEM-768`)** key encapsulation with HKDF-SHA256, **NIST FIPS 204 (`ML-DSA-65`)** update signatures over authenticated `header || nonce || ciphertext` envelopes (bound as AEAD AAD with replay protection), and **sorted-delta Top-K sparsification + symmetric INT8 quantization + `zlib`**.

## Key Findings (Honest Summary)
- **Downlink model broadcasts and `ML-DSA-65` signatures dominate total traffic—not `ML-KEM-768` caching.** With Float32+zlib downlink broadcasts across 15 rounds on non-IID MNIST, downlink accounts for **92.2%** of bidirectional wire traffic in AQ-PQFL (`22,806 KB` of `24,745 KB`) and **55.6%** in the Float32 baseline (`22,838 KB` of `41,071 KB`). `ML-DSA-65` signatures (`387.8 KB`) are **7.3× larger** than cached `ML-KEM-768` handshakes (`53.3 KB`).
- **Uplink vs. total bidirectional savings.** Sorted-delta Top-K + INT8 + `zlib` cuts uplink payloads by **91.7%** (`148.80 KB` → `12.34 KB` per update), which yields a **39.8% total bidirectional cut** vs. Classical `F32 DL` (**40.1%** vs. Naive PQC `F32 DL`) when downlink stays Float32+zlib. Adding **INT8-quantized aggregated downlink deltas** (`INT8 DL*`) cuts total bidirectional traffic to **`6,137.50 KB`** (**-85.1%** vs. Classical `F32 DL`, **-73.6%** vs. Classical `INT8 DL*`).
- **No accuracy gain claim.** Across 3 seeds (`42, 123, 2026`), AQ-PQFL averages **`88.72 ± 0.85%`** (`F32 DL`) and **`88.69 ± 0.88%`** (`INT8 DL*`) vs. **`89.19 ± 0.43%`** for `Float32+zlib` (a slight `-0.47%` to `-0.50%` mean accuracy trade-off).
- **`K=5` is a security policy choice, not a mathematical optimum.** Rekeying every 5 rounds bounds key-compromise exposure to 5 rounds at **`0.22%`** of total bidirectional traffic (`2.73%` of uplink in the 20-round sweep), vs. `1.07%` for per-round rekeying (`K=1`) and unbounded exposure for `static`.

## 1. Multi-Seed Core Benchmark & INT8 Downlink Ablation

Non-IID **MNIST** (`Dirichlet α=0.5`, 8 clients, 15 rounds, **3 seeds: `42, 123, 2026`**). All baselines use `zlib` compression, `ML-DSA-65` signatures, and exact bidirectional accounting via [accounting.py](accounting.py):

![Benchmark Results](benchmark_results.png)

| Architecture | Accuracy (mean ± SD) | Uplink (KB) | Downlink (KB) | KEM HS (KB) | DSA Sig (KB) | AEAD+Hdr (KB) | Total Wire (KB) | Energy (mJ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical ECDH + Float32+zlib + ML-DSA-65 (F32 DL) | 89.19 ± 0.43% | 17835.06 | 22837.56 | 7.50 | 387.77 | 3.28 | 41071.17 | 99173.02 |
| Naive ML-KEM-768 + Float32+zlib + ML-DSA-65 (F32 DL) | 89.19 ± 0.43% | 17835.06 | 22837.56 | 266.25 | 387.77 | 13.36 | 41340.00 | 99821.78 |
| AQ-PQFL (`ML-KEM K=5 + Top-K+INT8 + ML-DSA-65`, F32 DL) | 88.72 ± 0.85% | 1484.10 | 22806.07 | 53.25 | 387.77 | 13.36 | 24744.56 | 59756.29 |
| Classical ECDH + Float32+zlib + ML-DSA-65 (INT8 DL\*) | 89.19 ± 0.40% | 17835.63 | 5034.54 | 7.50 | 387.77 | 3.28 | 23268.73 | 56192.17 |
| **AQ-PQFL (`ML-KEM K=5 + Top-K+INT8 + ML-DSA-65`, INT8 DL\*)** | **88.69 ± 0.88%** | **1484.28** | **4198.84** | **53.25** | **387.77** | **13.36** | **6137.50** | **14832.28** |

> **\*Downlink delta fallback:** `INT8 DL*` broadcasts the INT8-quantized aggregated global update delta after round 1 instead of full `Float32+zlib` weights. Late-joining or dropped clients that miss one or more rounds cannot apply incremental deltas and must fall back to downloading a full model snapshot.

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
- **Mutual Auth, HKDF-SHA256, AAD, & Replay Protection (`pqc_crypto.py`):** Derives session keys via HKDF-SHA256 bound to `version`, `kem_alg`, and `key_epoch`; binds `PacketHeader` as AEAD AAD; signs `header || nonce || ciphertext` with `ML-DSA-65`; rejects duplicate `(client_id, round, key_epoch, nonce)` tuples; and signs both the server's `ML-KEM-768` public key and broadcast global model hashes with the server's `ML-DSA-65` identity key.
- **Hardened Flower Server (`run_flower_sim.py`):** Persists per-client sessions in Flower's `context.state` (`ConfigRecord`) with zero plaintext keys on disk; accepts **one update per `client_id` per `round`**; and applies `float64`-safe **L2 norm clipping** (`max_norm=5.0`) before uniform-weight FedAvg.
- **Enforced rotation and freshness:** The server accepts only its current key epoch. Clients refuse broadcasts that are not newer than the last one they accepted, or that were signed for another run or client.
- **Dropout recovery:** A failed client no longer aborts training. Any sampled client without a verified update gets a fresh signed `ML-KEM-768` key next round. Try it with `python run_flower_sim.py --drop 0:6`.
- **Bytes as sent:** Models and updates travel as the compressed bytes that are counted. Downlink is counted when sent and uplink when received, including rejected traffic. `Flower KB` is the protobuf message size, measured separately from `ByteLedger`; it excludes gRPC/TLS/IP overhead.

[flower_summary.csv](flower_summary.csv) (`MNIST α=0.5`, 6 clients, 8 rounds, `48/48` verified): the ledger totals `10,076.20 KB` against `10,092.30 KB` serialized by Flower (0.16% framing). Client shuffling is not seeded yet, so accuracy varies slightly between runs.

| Rnd | Acc (%) | Verified | HS | Clipped | Uplink (KB) | Downlink (KB) | KEM (KB) | DSA (KB) | AEAD (KB) | Total (KB) | Flower KB | Energy (mJ) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.44% | 6/6 | 6 | 0 | 66.17 | 1128.26 | 13.31 | 58.17 | 0.67 | 1266.58 | 1268.93 | 3059.48 |
| 2 | 67.89% | 6/6 | 0 | 0 | 71.38 | 1136.97 | 0.00 | 38.78 | 0.67 | 1247.79 | 1249.69 | 3013.56 |
| 3 | 79.67% | 6/6 | 0 | 0 | 72.87 | 1138.56 | 0.00 | 38.78 | 0.67 | 1250.88 | 1252.78 | 3021.50 |
| 4 | 83.96% | 6/6 | 0 | 0 | 73.80 | 1139.62 | 0.00 | 38.78 | 0.67 | 1252.87 | 1254.77 | 3026.78 |
| 5 | 85.53% | 6/6 | 0 | 0 | 75.80 | 1140.33 | 0.00 | 38.78 | 0.67 | 1255.58 | 1257.48 | 3032.80 |
| 6 | 86.76% | 6/6 | 6 | 0 | 75.43 | 1140.98 | 13.31 | 58.17 | 0.67 | 1288.56 | 1290.92 | 3112.16 |
| 7 | 87.59% | 6/6 | 0 | 0 | 76.24 | 1141.23 | 0.00 | 38.78 | 0.67 | 1256.92 | 1258.82 | 3035.20 |
| 8 | 88.4% | 6/6 | 0 | 0 | 76.39 | 1141.18 | 0.00 | 38.78 | 0.67 | 1257.02 | 1258.91 | 3035.69 |

## Limitations
- **Registered-insider poisoning:** Per-update L2 norm clipping prevents extreme magnitudes (e.g., `1e30`) from blowing up model weights, but it is **not** a full Byzantine-robust aggregation rule (a compromised registered client can still craft bounded directional poisoning attacks; defenses like Krum, Trimmed Mean, or coordinate-wise Median are out of scope).
- **Server visibility / privacy:** The server decrypts client updates in plaintext prior to aggregation. This prototype protects confidentiality and integrity *in transit* against network eavesdroppers and impersonators—it does **not** protect client updates from an honest-but-curious or compromised server (no Secure Aggregation, homomorphic encryption, or differential privacy).
- **Scope of the `15/15` attack result:** The Normal vs. Attack table only demonstrates that `ML-DSA-65` signature verification blocks an *unauthenticated / impersonating* rogue client when compared against an unauthenticated baseline; it does not evaluate adaptive or insider attacks.
- **Dataset & hardware simulation:** Experiments run on **MNIST** with an analytical 250 kbps IEEE 802.15.4 energy model and loopback UDP/CoAP sockets on Apple Silicon—not real IoT intrusion datasets (e.g., CIC-IoT-2023) or power/RAM measurements on physical microcontroller hardware (e.g., Cortex-M4 / nRF52840 / ESP32).
- **Single-seed secondary tables:** Multi-seed `mean ± SD` (`42, 123, 2026`) is reported in `run_benchmark.py` (`benchmark_summary.csv`). The ablation (`run_ablation.py`), rotation sweep (`run_rotation_sweep.py`), and attack evaluation (`run_attack_eval.py`) tables currently use a single seed (`42`).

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
- `tests/test_security.py` — 30 security, protocol, and byte-accounting tests.
- `tests/test_flower_live.py` — Live Flower run with a client dropped in a rekey round (slower).

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_security.py" -v
python -m unittest tests.test_flower_live -v   # live Flower run, slower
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
# Build image and run the 30 security, protocol & byte-accounting tests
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

