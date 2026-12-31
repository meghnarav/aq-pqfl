# AQ-PQFL: Post-Quantum Federated Learning Byte-Budget Measurement Study

A measurement study of what post-quantum cryptography costs in federated learning (FL), and how much of that cost compression recovers. Clients and server authenticate each other with `ML-DSA-65` (NIST FIPS 204), agree on session keys with `ML-KEM-768` (NIST FIPS 203), and encrypt updates with AES-256-GCM. Updates are compressed with Top-K sparsification, INT8 quantization, and `zlib`.

Every experiment below runs the same protocol code, [fl_protocol.py](fl_protocol.py), either in process or through Flower.

## Key findings

MNIST with all 60,000 training images, 8 clients, 15 rounds, 10 seeds:

- **Post-quantum security adds 2.1% to total traffic without compression, and 15.1% with it.** The extra is about 888 KB in both cases, so it matters more as the rest shrinks.
- **Signatures are the cost, not key exchange.** `ML-DSA-65` signatures take 853 KB and `ML-KEM-768` 53 KB.
- **Compression cuts total traffic by 84.4%** (43,317 to 6,770 KB). Compressing only the uplink gives 41.6%, because the model downlink then dominates.
- **On real IoT traffic with a 27 KB model, post-quantum security adds 14.9% uncompressed and 107% compressed.** Signatures are 50% of the compressed traffic (section 6).
- **Compression costs a small but consistent amount of accuracy on MNIST:** 0.43 ± 0.06 percentage points (paired mean ± standard error).
- **`K=5` is a policy choice, not an optimum.** It limits a leaked session key to five rounds of updates, and costs 1.52% more traffic than never rotating.

## 1. Main benchmark

Non-IID MNIST (Dirichlet α=0.5). Accuracy is mean ± SD over 10 seeds; the paired difference is mean ± standard error. Traffic is in KB, both directions. The classical suite is X25519 + Ed25519, with the same protocol and rotation.

![Benchmark results](benchmark_results.png)

| Configuration | Accuracy (%) | vs. first row (pp) | Uplink | Downlink | Key exch. | Signatures | Framing | **Total** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical K=5, Float32 up, Float32 down | 94.89 ± 0.81 | n/a | 19,531 | 22,866 | 2 | 16 | 13 | 42,428 |
| Post-quantum K=5, Float32 up, Float32 down | 94.89 ± 0.81 | +0.00 ± 0.00 | 19,531 | 22,866 | 53 | 853 | 13 | 43,317 |
| Post-quantum K=1, Float32 up, Float32 down | 94.89 ± 0.81 | +0.00 ± 0.00 | 19,531 | 22,866 | 266 | 1,163 | 13 | 43,840 |
| AQ-PQFL K=5, Top-K+INT8 up, Float32 down | 94.49 ± 0.78 | -0.40 ± 0.06 | 1,570 | 22,823 | 53 | 853 | 13 | 25,313 |
| Classical K=5, Top-K+INT8 up, INT8 down | 94.46 ± 0.82 | -0.43 ± 0.06 | 1,570 | 4,281 | 2 | 16 | 13 | 5,882 |
| AQ-PQFL K=5, Top-K+INT8 up, INT8 down | 94.46 ± 0.82 | -0.43 ± 0.06 | 1,570 | 4,281 | 53 | 853 | 13 | 6,770 |

Classical and post-quantum runs with the same compression train identically, so their accuracy is equal by construction. The INT8 downlink sends the quantized model change to clients whose last update was accepted, and the full model to everyone else.

## 2. Compression ablation

Same protocol, with a Float32 downlink; only the uplink encoding changes. Mean ± SD over 3 seeds.

![Compression ablation](ablation_results.png)

| Uplink encoding | Accuracy (%) | KB per update | Uplink cut | Total cut | Total (KB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 + zlib (baseline) | 94.51 ± 1.03 | 162.96 | 0.0% | 0.0% | 43,341 |
| Top-K only | 93.93 ± 0.92 | 41.95 | 74.26% | 33.61% | 28,774 |
| INT8 only | 94.49 ± 0.96 | 31.55 | 80.64% | 36.37% | 27,576 |
| Top-K + INT8 (AQ-PQFL) | 94.00 ± 0.91 | 13.24 | 91.87% | 41.55% | 25,331 |

INT8 alone provides most of the saving. In these runs Top-K accounts for the accuracy loss, and no error feedback is used.

**AEAD ciphers.** On update-sized messages, AES-256-GCM encrypts at 3,570 MB/s and ChaCha20-Poly1305 at 1,053 MB/s. This was measured on Apple Silicon, which has AES instructions. It does not carry over to microcontrollers without them, where ChaCha20-Poly1305 is often preferred.

## 3. Key-rotation sweep

20 rounds, INT8 downlink, seed 42. Training is identical for every K, so only traffic changes. Rekey cost is the extra traffic compared with never rotating. It includes the signature on the server's new public key, which is larger than the key exchange itself.

![Key-rotation sweep](rotation_sweep.png)

| K | Rounds exposed per key | Handshakes | Rekey cost (KB) | Rekey cost (%) | Total (KB) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 160 | 828.43 | 9.65% | 9,409 |
| 2 | 2 | 80 | 392.41 | 4.57% | 8,973 |
| 5 (default) | 5 | 32 | 130.8 | 1.52% | 8,712 |
| 10 | 10 | 16 | 43.6 | 0.51% | 8,624 |
| 20 | 20 | 8 | 0.0 | 0.0% | 8,581 |
| static | whole run (20) | 8 | 0.0 | 0.0% | 8,581 |

## 4. Impersonation attack

An extra participant without a registered key submits −5× the mean honest update every round. Mean ± SD over 3 seeds, Float32 downlink.

![Impersonation attack](attack_comparison.png)

| Scenario | Suite | Accuracy (%) | Forged updates rejected | Total (KB) |
| --- | --- | ---: | ---: | ---: |
| normal | No signatures (X25519) | 94.00 ± 0.91 | n/a | 24,426 |
| normal | Classical (X25519 + Ed25519) | 94.00 ± 0.91 | n/a | 24,442 |
| normal | Post-quantum (ML-KEM-768 + ML-DSA-65) | 94.00 ± 0.91 | n/a | 25,331 |
| attack | No signatures (X25519) | 90.82 ± 1.40 | 0/45 | 27,434 |
| attack | Classical (X25519 + Ed25519) | 94.00 ± 0.91 | 45/45 | 27,498 |
| attack | Post-quantum (ML-KEM-768 + ML-DSA-65) | 94.00 ± 0.91 | 45/45 | 28,562 |

Without signatures the attacker costs 3.2 points of accuracy, with L2 clipping active. Classical signatures stop this attacker as well as post-quantum ones do. What `ML-DSA-65` adds is resistance to forgery by a quantum computer, which this experiment cannot show. Section 5 covers a registered client that turns malicious.

## 5. Malicious insider

Here 1 or 2 extra clients are registered, so their signatures are valid and all their updates pass every protocol check. They see all honest updates each round and send a poisoned one. The server uses FedAvg, trimmed mean, or Krum after the same L2 clipping, and is told the true number of insiders, which is the best case for the defenses. Final accuracy (%), mean ± SD over 3 seeds, 8 honest clients. "Compressed" is Top-K+INT8, otherwise Float32.

![Malicious insider](robustness_results.png)

| Insiders | Attack | FedAvg | Trimmed mean | Krum | FedAvg, compressed | Trimmed mean, compressed | Krum, compressed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (tolerates 1) | None | 94.51 ± 1.03 | 94.02 ± 1.60 | 74.55 ± 3.21 | 94.00 ± 0.91 | 92.66 ± 1.73 | 71.53 ± 0.76 |
| 1 | Large flip (−5× mean) | 89.77 ± 2.81 | 92.30 ± 2.30 | 79.47 ± 10.77 | 90.73 ± 1.40 | 91.29 ± 2.41 | 69.56 ± 1.21 |
| 1 | Small flip (−0.5× mean) | 94.07 ± 1.06 | 93.31 ± 1.74 | 71.81 ± 5.61 | 93.47 ± 1.10 | 91.81 ± 2.10 | 69.56 ± 1.21 |
| 1 | A Little Is Enough | 94.38 ± 0.90 | 94.03 ± 1.28 | 79.47 ± 10.77 | 93.74 ± 1.24 | 93.00 ± 1.69 | 70.81 ± 1.13 |
| 0 (tolerates 2) | None | 94.51 ± 1.03 | 93.29 ± 2.15 | 73.28 ± 4.51 | 94.00 ± 0.91 | 90.98 ± 2.89 | 70.27 ± 1.86 |
| 2 | Large flip (−5× mean) | 76.02 ± 2.15 | 87.13 ± 2.73 | 79.47 ± 10.77 | 66.91 ± 5.16 | 87.07 ± 3.14 | 69.56 ± 1.21 |
| 2 | Small flip (−0.5× mean) | 93.46 ± 1.37 | 90.51 ± 3.73 | 71.81 ± 5.61 | 92.78 ± 1.15 | 88.80 ± 3.70 | 69.56 ± 1.21 |
| 2 | A Little Is Enough | 93.94 ± 1.01 | 92.99 ± 1.31 | 79.47 ± 10.77 | 93.59 ± 1.33 | 91.84 ± 2.34 | 70.81 ± 1.13 |

- **Neither defense is good enough to be the default on this data.** (On N-BaIoT, trimmed mean is: see section 6.) Trimmed mean clearly helps only against 2 insiders sending large flips: 87.1% against 76.0% for FedAvg, or 87.1% against 66.9% with compression. Without an attack, and against the two subtler attacks, its mean accuracy is below FedAvg's.
- **Compression makes trimmed mean more expensive.** With no attack it costs 0.5 points (tolerating 1) and 1.2 (tolerating 2) on Float32 updates, but 1.3 and 3.0 on compressed ones. A likely cause is that Top-K zeroes 80% of each update, so the few clients that do send a value look like outliers.
- **Krum never chose an insider, but loses 15 to 24 points anyway.** It keeps one update per round, and with non-IID data the same client wins at least 91% of rounds on average, so the model mostly learns that client's data.
- **These attacks only try to lower accuracy.** Krum always picks an insider that sends the honest average, so an attacker hiding a targeted backdoor in a near-average update may do better. That is not tested here.

## 6. Real IoT traffic (N-BaIoT)

[N-BaIoT](https://doi.org/10.24432/C5RC8J) (Meidan et al., 2018, CC BY 4.0) is traffic from 9 commercial IoT devices, benign and under 10 attacks from the Mirai and BASHLITE (gafgyt) botnets. Each device is one client. Two of them have no Mirai traffic.

[prepare_nbaiot.py](prepare_nbaiot.py) removes exact duplicate rows, trains on the first two thirds of each recording, and tests on the last third. Each seed trains on 1,000 rows per device and traffic class; the 44,500 test rows never change. The model is a 27 KB MLP over 115 features and 11 classes.

![N-BaIoT benchmark](nbaiot_benchmark_results.png)

9 clients, 15 rounds, 10 seeds. Traffic in KB, both directions.

| Configuration | Accuracy (%) | Macro-F1 (%) | Uplink | Downlink | Key exch. | Signatures | **Total** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical K=5, Float32 up, Float32 down | 71.33 ± 0.20 | 64.84 | 3,207 | 3,445 | 2 | 19 | **6,687** |
| Post-quantum K=5, Float32 up, Float32 down | 71.33 ± 0.20 | 64.84 | 3,207 | 3,445 | 60 | 960 | **7,687** |
| Post-quantum K=1, Float32 up, Float32 down | 71.33 ± 0.20 | 64.84 | 3,207 | 3,445 | 300 | 1,309 | **8,275** |
| AQ-PQFL K=5, Top-K+INT8 up, Float32 down | 71.33 ± 0.06 | 64.78 | 246 | 3,442 | 60 | 960 | **4,723** |
| Classical K=5, Top-K+INT8 up, INT8 down | 71.36 ± 0.11 | 64.85 | 246 | 656 | 2 | 19 | **937** |
| AQ-PQFL K=5, Top-K+INT8 up, INT8 down | 71.36 ± 0.11 | 64.85 | 246 | 656 | 60 | 960 | **1,937** |

- **Post-quantum overhead is far larger for a small IoT model:** 14.9% without compression and 107% with it, so post-quantum security about doubles compressed traffic. Signatures alone are 50% of it. Signing once per session instead of every message is the obvious next step.
- **Compression costs no measurable accuracy here** and cuts post-quantum traffic by 74.8%.
- **Accuracy is limited by a few look-alike attacks.** Benign traffic is recognized 99.8% of the time, but `gafgyt/junk` only 3% (mistaken for `gafgyt/combo`), `gafgyt/udp` 30% (mistaken for `gafgyt/tcp`), and `mirai/ack` 17% (mistaken for the Mirai UDP floods). [nbaiot_class_recall.csv](nbaiot_class_recall.csv) has every class.

**Malicious insiders.** The section 5 experiment on this data ([nbaiot_robustness_summary.csv](nbaiot_robustness_summary.csv), 3 seeds) gives a different answer from MNIST. Two insiders sending large flips cut FedAvg from 71.4% to 66.0% with Float32 updates and to 68.0% with compressed ones. Trimmed mean holds 71.2% and 70.6%, and costs at most 0.1 points when there is no attack. Krum costs under 1 point instead of about 20. The other attacks barely change accuracy.

The likely reason is that these clients are more alike than the MNIST ones: apart from the two devices without Mirai, sampling gives every client the same class proportions. Real traffic volumes are less even, so this is a mild case of non-IID data.

## 7. Constrained transport

Real round-1 client messages (packet, signature, and key-exchange ciphertext) from 4 clients, sent in 102-byte chunks over loopback CoAP/UDP and checked by SHA-256 after reassembly.

![Transport results](transport_results.png)

| Configuration | Verified | Uplink sent (KB) | Chunks per update | Mean latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| Classical, Float32 | 4/4 | 687.67 | 1726.2 | 919.43 |
| Classical, Top-K+INT8 | 4/4 | 50.68 | 127.5 | 66.26 |
| AQ-PQFL, Top-K+INT8 | 4/4 | 67.48 | 169.8 | 104.03 |

The post-quantum suite sends 33% more uplink than the classical suite with the same compression. Round 1 is the worst case, because it includes a key exchange.

Loopback has no loss or radio airtime, so latency reflects message count and local processing, and it varies between runs. A 102-byte chunk becomes a 127-byte CoAP message. With IPv6 and UDP headers it no longer fits one 127-byte 802.15.4 frame unless 6LoWPAN compresses or fragments it.

## 8. Flower integration

[run_flower_sim.py](run_flower_sim.py) runs the protocol through Flower's `ServerApp` and `ClientApp` (6 clients, 8 rounds, seed 42):

| Round | Accuracy (%) | Verified | Handshakes | Ledger (KB) | Flower messages (KB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 78.36 | 6/6 | 6 | 1274.71 | 1277.08 |
| 2 | 87.35 | 6/6 | 0 | 1256.55 | 1258.46 |
| 3 | 89.22 | 6/6 | 0 | 1258.73 | 1260.64 |
| 4 | 91.18 | 6/6 | 0 | 1260.41 | 1262.32 |
| 5 | 91.58 | 6/6 | 0 | 1260.73 | 1262.64 |
| 6 | 93.19 | 6/6 | 6 | 1294.93 | 1297.29 |
| 7 | 94.2 | 6/6 | 0 | 1261.36 | 1263.27 |
| 8 | 94.18 | 6/6 | 0 | 1263.32 | 1265.23 |

The ledger totals 10,130.74 KB and Flower's own protobuf messages 10,146.93 KB, a 0.16% difference. gRPC, TLS, and IP overhead is not included. For the same settings, `fl_simulation.run_federation` gives the same accuracy in every round.

### Protocol rules

- **Mutual authentication:** clients sign every update. The server signs every model and key-exchange key, bound to the run, round, key epoch, and (for keys) the target client.
- **Freshness:** the server accepts only its current round, model, and key epoch, and one update per client per round. Clients refuse broadcasts that are not newer than the last one they accepted.
- **Recovery:** a client that drops out or is rejected gets a new key and the full model next round. Try `python run_flower_sim.py --drop 0:6`.
- **Strict decoding:** no `pickle`. Every payload is checked against the model's layer names and shapes before memory is allocated, and decompression is bounded.
- **Aggregation:** L2 clipping (`max_norm=5.0`), then equal weights by default, because the server cannot verify a client's claimed sample count.

## Limitations

- **Malicious registered clients:** signatures do not stop them, and trimmed mean helps on N-BaIoT but costs accuracy on MNIST, and Krum fails on MNIST (sections 5 and 6). FedAvg stays the default. Targeted backdoors are not tested, and the attackers use the same compression as honest clients.
- **Server trust:** the server sees each client's update in plaintext. There is no secure aggregation or differential privacy.
- **Simulation only:** there are no measurements on microcontrollers, real radios, or lossy links. The `127B Frames (min)` column in the CSV files is a lower bound calculated from byte counts.
- **Two datasets, small models:** N-BaIoT is real IoT traffic, but its clients get equal numbers of rows per class, and its features are scaled with statistics pooled over all devices, which a deployment would have to compute securely. The ablation, rotation, impersonation, transport, and Flower results are MNIST only.
- **Small samples:** the ablation, attack, and insider tables use 3 seeds and the rotation sweep uses 1. A seed changes the data split as well as the training.

## Project structure

- `fl_protocol.py`: the round protocol for server and client, shared by everything below.
- `fl_simulation.py`: in-process training over that protocol, and the parallel experiment runner.
- `pqc_crypto.py`: key exchange, signatures, session keys, packet header, and replay cache.
- `compression.py`: Top-K, INT8, and the binary payload format.
- `accounting.py`: `ByteLedger`, which counts traffic by component.
- `model_and_data.py`: models, datasets, and the non-IID split.
- `prepare_nbaiot.py`: downloads N-BaIoT and builds the sample used by `--dataset nbaiot`.
- `plotting.py`: shared chart helpers.
- `run_benchmark.py`, `run_ablation.py`, `run_rotation_sweep.py`, `run_attack_eval.py`, `run_robustness_eval.py`, `run_transport_eval.py`, `run_flower_sim.py`: the experiments in sections 1 to 8.
- `tests/test_security.py`: unit tests. `tests/test_flower_live.py`: live Flower runs, slower. [CI](.github/workflows/tests.yml) runs both in the Docker image on every pull request.

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_security.py" -v
python -m unittest tests.test_flower_live -v   # live Flower runs, slower
python run_benchmark.py        # 60 runs in parallel, about 3 minutes on 10 cores
python run_ablation.py
python run_rotation_sweep.py
python run_attack_eval.py
python run_robustness_eval.py  # 138 runs, about 6 minutes on 10 cores
python run_transport_eval.py
python run_flower_sim.py

# Real IoT traffic. Downloads 1.8 GB once; needs bsdtar (macOS has it, Debian: libarchive-tools)
python prepare_nbaiot.py
python run_benchmark.py --dataset nbaiot        # about 5 minutes
python run_robustness_eval.py --dataset nbaiot  # about 13 minutes
```

Results for other datasets go to their own files, such as `nbaiot_benchmark_summary.csv`.

Accuracy and byte counts are reproducible for a given seed on the same machine. Add `--train-samples 8000` for a quicker run on a class-balanced subset.

## Running with Docker / OrbStack

The [Dockerfile](Dockerfile) uses a multi-stage build on a Python 3.11 base image pinned by digest. It compiles `liboqs 0.17.0` from source and installs [requirements.txt](requirements.txt). [docker-compose.yml](docker-compose.yml) runs the suite cleanly and includes an optional `eclipse-mosquitto:2` broker profile for MQTT QoS 1 transport benchmarking over a real container bridge network.

```bash
# Build image and run the unit tests
docker compose run --rm aq-pqfl

# Run any benchmark inside the container (outputs persist to the host directory)
docker compose run --rm aq-pqfl python run_benchmark.py --dataset mnist --alpha 0.5 --rounds 15 --clients 8 --seeds 42,123,2026
docker compose run --rm aq-pqfl python run_ablation.py
docker compose run --rm aq-pqfl python run_rotation_sweep.py
docker compose run --rm aq-pqfl python run_attack_eval.py --mode both

# Run MQTT QoS 1 transport benchmark against an Eclipse Mosquitto container
# (writes transport_mqtt_summary.csv and transport_mqtt_results.png)
docker compose --profile mqtt up --abort-on-container-exit --exit-code-from mqtt-eval
docker compose --profile mqtt down
```

## Copyright

Copyright © 2027 Meghna Ravikumar. All rights reserved. No part of this software may be reproduced or distributed without permission.
