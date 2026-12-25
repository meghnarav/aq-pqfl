"""
Issue #3: Constrained Application-Layer Chunked Transport Benchmark for AQ-PQFL.

Sends real encrypted and `ML-DSA-65`-signed federated updates (both baselines
use `zlib` compression for an apples-to-apples comparison) split into **102-byte
application-layer payload chunks** (modeling 127B - 25B 802.15.4/6LoWPAN budget
**before** actual CoAP/UDP/IPv6 headers added on the wire) over a real local
loopback transport (`aiocoap` IPv6 UDP by default, or Mosquitto MQTT if running).

Uses shared `ByteLedger` to account explicitly for all five components:
`uplink_payload_bytes`, `downlink_model_bytes`, `kem_handshake_bytes`,
`dsa_signature_bytes`, and `aead_framing_bytes`.

Outputs: transport_summary.csv, transport_results.png
"""

import argparse
import asyncio
import csv
import hashlib
import os
import socket
import struct
import threading
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import aiocoap
import aiocoap.resource as resource

from accounting import ACCOUNTING_CSV_COLUMNS, ByteLedger
from compression import compress_gradients, profile_iot_radio
from model_and_data import load_federated_dataset
from pqc_crypto import ClassicalECDHManager, MLDSASigner, PQCSessionManager
from run_benchmark import compute_model_digest, train_local_client


MTU_BYTES = 127
HEADER_OVERHEAD = 25
CHUNK_PAYLOAD = MTU_BYTES - HEADER_OVERHEAD  # 102B app-layer chunk (before CoAP/UDP/IPv6 headers)
FRAME_HDR_FMT = "!IHH"  # update_id (4B), seq (2B), total_chunks (2B)


def is_mosquitto_running(host: str = "127.0.0.1", port: int = 1883) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.25)
    try:
        sock.connect((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def find_free_udp_port() -> int:
    sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    sock.bind(("::1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def chunk_bytes(data: bytes, chunk_size: int = CHUNK_PAYLOAD) -> list[bytes]:
    return [data[i : i + chunk_size] for i in range(0, len(data), chunk_size)] or [b""]


class FLUpdateResource(resource.Resource):
    """CoAP resource that reassembles 102B app-layer chunks and echoes the SHA-256 digest."""

    def __init__(self):
        super().__init__()
        self.buffers: dict[int, dict[int, bytes]] = {}
        self.expected: dict[int, int] = {}
        self.received_chunks = 0

    async def render_post(self, request):
        hdr_size = struct.calcsize(FRAME_HDR_FMT)
        update_id, seq, total = struct.unpack(FRAME_HDR_FMT, request.payload[:hdr_size])
        body = request.payload[hdr_size:]
        self.received_chunks += 1

        if update_id not in self.buffers:
            self.buffers[update_id] = {}
            self.expected[update_id] = total
        self.buffers[update_id][seq] = body

        if len(self.buffers[update_id]) == self.expected[update_id]:
            ordered = b"".join(self.buffers[update_id][i] for i in range(total))
            digest = hashlib.sha256(ordered).digest()
            del self.buffers[update_id]
            del self.expected[update_id]
            return aiocoap.Message(code=aiocoap.CHANGED, payload=digest)

        return aiocoap.Message(code=aiocoap.CHANGED, payload=b"OK")


async def run_coap_benchmark(updates: list[tuple[str, bytes]], ledger: ByteLedger) -> dict:
    """Sends chunked signed encrypted updates over loopback CoAP/UDP (CON with ACKs)."""
    port = find_free_udp_port()
    root = resource.Site()
    fl_res = FLUpdateResource()
    root.add_resource(["fl", "update"], fl_res)

    server_ctx = await aiocoap.Context.create_server_context(
        root, bind=("::1", port), transports=["udp6"]
    )
    client_ctx = await aiocoap.Context.create_client_context(transports=["udp6"])
    uri = f"coap://[::1]:{port}/fl/update"

    latencies_ms = []
    fragment_counts = []
    sent_bytes = 0
    verified = 0

    try:
        for update_id, (_cid_lbl, blob) in enumerate(updates):
            chunks = chunk_bytes(blob, CHUNK_PAYLOAD)
            expected_digest = hashlib.sha256(blob).digest()
            total_chunks = len(chunks)

            t0 = time.perf_counter()
            last_payload = b""
            for seq, chunk in enumerate(chunks):
                hdr = struct.pack(FRAME_HDR_FMT, update_id, seq, total_chunks)
                msg = aiocoap.Message(
                    code=aiocoap.POST,
                    uri=uri,
                    payload=hdr + chunk,
                    transport_tuning=aiocoap.Reliable,
                )
                resp = await client_ctx.request(msg).response
                last_payload = resp.payload
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if last_payload == expected_digest:
                verified += 1
            else:
                raise RuntimeError(f"CoAP integrity check failed for update {update_id}")

            latencies_ms.append(elapsed_ms)
            fragment_counts.append(total_chunks)
            sent_bytes += len(blob)
    finally:
        await client_ctx.shutdown()
        await server_ctx.shutdown()

    total_time_s = sum(latencies_ms) / 1000.0
    sent_kb = sent_bytes / 1024.0
    radio_energy = profile_iot_radio(ledger.total_wire_bytes, mtu_bytes=MTU_BYTES)["radio_energy_mj"]

    return {
        "transport": "CoAP/UDP (aiocoap loopback, 102B app chunks)",
        "updates": len(updates),
        "verified": verified,
        "sent_uplink_kb": round(sent_kb, 2),
        "total_fragments": sum(fragment_counts),
        "received_fragments": fl_res.received_chunks,
        "avg_fragments": round(float(np.mean(fragment_counts)), 1),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "total_time_ms": round(sum(latencies_ms), 2),
        "throughput_kb_s": round(sent_kb / max(1e-9, total_time_s), 2),
        "ledger": ledger,
        "sim_radio_energy_mj": round(radio_energy, 2),
    }


def prepare_updates(dataset: str, alpha: float, num_clients: int, top_k_ratio: float, seed: int = 42):
    """Generates apples-to-apples zlib-compressed, encrypted, ML-DSA-65-signed updates."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load_federated_dataset(dataset=dataset, num_clients=num_clients, alpha=alpha, seed=seed)
    model = data["model_fn"]()
    model_digest = compute_model_digest(model)
    dl_blob_len = len(compress_gradients(model.state_dict(), top_k_ratio=1.0, quantize_int8=False))

    float32_updates = []
    aq_updates = []
    f32_ledger = ByteLedger()
    aq_ledger = ByteLedger()

    pqc_agents = [
        PQCSessionManager(kem_alg="ML-KEM-768", rotation_interval=5, client_id=f"client-{i}")
        for i in range(num_clients)
    ]
    ecdh_agents = [ClassicalECDHManager() for _ in range(num_clients)]
    signers = [MLDSASigner("ML-DSA-65") for _ in range(num_clients)]

    for cid in range(num_clients):
        delta = train_local_client(model, data["client_loaders"][cid], epochs=data["local_epochs"], lr=data["lr"])

        # Baseline: Float32 + zlib + X25519 + ML-DSA-65 (apples-to-apples)
        raw_z = compress_gradients(delta, top_k_ratio=1.0, quantize_int8=False)
        raw_res = ecdh_agents[cid].encrypt_payload(raw_z)
        raw_sig, _ = signers[cid].sign(raw_res["packet_bytes"])
        raw_on_wire = raw_res["packet_bytes"] + raw_sig
        float32_updates.append((f"client-{cid}", raw_on_wire))
        f32_ledger.add(
            uplink_payload_bytes=len(raw_z),
            downlink_model_bytes=dl_blob_len,
            kem_handshake_bytes=raw_res["handshake_bytes"],
            dsa_signature_bytes=len(raw_sig),
            aead_framing_bytes=raw_res["framing_bytes"],
        )

        # AQ-PQFL: Sorted-delta Top-K + INT8 + zlib + ML-KEM-768 + ML-DSA-65
        comp_z = compress_gradients(delta, top_k_ratio=top_k_ratio, quantize_int8=True)
        aq_res = pqc_agents[cid].encrypt_payload(
            comp_z, client_id=f"client-{cid}", round_num=1, model_hash=model_digest
        )
        aq_sig, _ = signers[cid].sign_packet(
            aq_res["header_bytes"], aq_res["nonce"], aq_res["ciphertext"]
        )
        aq_on_wire = aq_res["packet_bytes"] + aq_sig
        aq_updates.append((f"client-{cid}", aq_on_wire))
        aq_ledger.add(
            uplink_payload_bytes=len(comp_z),
            downlink_model_bytes=dl_blob_len,
            kem_handshake_bytes=aq_res["handshake_bytes"],
            dsa_signature_bytes=len(aq_sig),
            aead_framing_bytes=aq_res["framing_bytes"],
        )

    return (float32_updates, f32_ledger), (aq_updates, aq_ledger)


def plot_transport_results(rows: list[dict], dataset: str, alpha: float, num_clients: int):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    labels = ["Float32 + zlib\n(X25519 + ML-DSA-65)", "AQ-PQFL (Top-K+INT8)\n(ML-KEM + ML-DSA-65)"]
    colors = ["#64748b", "#0d9488"]

    lat = [r["mean_latency_ms"] for r in rows]
    frags = [r["avg_fragments"] for r in rows]
    total_ms = [r["total_time_ms"] for r in rows]
    tp = [r["throughput_kb_s"] for r in rows]

    b1 = axes[0].bar(labels, lat, color=colors, edgecolor="#0f172a", linewidth=0.5)
    axes[0].set_title("Mean Uplink Latency (102B App Chunks)")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_ylim(0, max(lat) * 1.25)
    axes[0].grid(True, axis="y", alpha=0.3)
    for bar, v in zip(b1, lat):
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + max(lat) * 0.025, f"{v:,.1f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")

    b2 = axes[1].bar(labels, frags, color=colors, edgecolor="#0f172a", linewidth=0.5)
    axes[1].set_title("102B App-Layer Chunks per Update*")
    axes[1].set_ylabel("CoAP/UDP Messages Sent")
    axes[1].set_ylim(0, max(frags) * 1.25)
    axes[1].grid(True, axis="y", alpha=0.3)
    for bar, v in zip(b2, frags):
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + max(frags) * 0.025, f"{v:,.0f} chunks", ha="center", va="bottom", fontsize=9, fontweight="bold")

    b3 = axes[2].bar(labels, tp, color=colors, edgecolor="#0f172a", linewidth=0.5)
    axes[2].set_title("Effective Socket Throughput (KB/s)")
    axes[2].set_ylabel("Throughput (KB/s)")
    axes[2].set_ylim(0, max(tp) * 1.28)
    axes[2].grid(True, axis="y", alpha=0.3)
    for bar, v, tms in zip(b3, tp, total_ms):
        axes[2].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + max(tp) * 0.025, f"{v:,.1f} KB/s\n({tms:,.0f} ms total)", ha="center", va="bottom", fontsize=8.5)

    transport_hdr = rows[0]["transport"]
    fig.suptitle(
        f"Loopback Transport Benchmark ({transport_hdr}) — {dataset.upper()} (α={alpha}, {num_clients} signed updates, SHA-256 verified)\n"
        "*102B application-layer chunks (127B - 25B model) before CoAP/MQTT/UDP/TCP/IP headers",
        fontsize=11,
        y=1.05,
    )
    plt.tight_layout()
    plt.savefig("transport_results.png", dpi=200, bbox_inches="tight")


def run_mqtt_benchmark(
    updates: list[tuple[str, bytes]],
    ledger: ByteLedger,
    broker_host: str,
    broker_port: int,
) -> dict:
    """Sends chunked signed encrypted updates over MQTT QoS 1 with SHA-256 reassembly check."""
    import paho.mqtt.client as mqtt

    topic_prefix = f"aqpqfl/{int(time.time() * 1000)}"
    buffers: dict[int, dict[int, bytes]] = {}
    expected_counts: dict[int, int] = {}
    digests: dict[int, bytes] = {}
    done_events: dict[int, threading.Event] = {}
    sub_ready = threading.Event()
    received_chunks = 0
    lock = threading.Lock()
    hdr_size = struct.calcsize(FRAME_HDR_FMT)

    def on_sub_connect(client, userdata, flags, reason_code, properties):
        client.subscribe(f"{topic_prefix}/#", qos=1)

    def on_subscribe(client, userdata, mid, reason_code_list, properties):
        sub_ready.set()

    def on_message(client, userdata, msg):
        nonlocal received_chunks
        update_id, seq, total = struct.unpack(FRAME_HDR_FMT, msg.payload[:hdr_size])
        body = msg.payload[hdr_size:]
        with lock:
            received_chunks += 1
            if update_id not in buffers:
                buffers[update_id] = {}
                expected_counts[update_id] = total
            buffers[update_id][seq] = body
            if len(buffers[update_id]) == expected_counts[update_id]:
                ordered = b"".join(buffers[update_id][i] for i in range(total))
                digests[update_id] = hashlib.sha256(ordered).digest()
                del buffers[update_id]
                del expected_counts[update_id]
                ev = done_events.get(update_id)
                if ev is not None:
                    ev.set()

    sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    sub.on_connect = on_sub_connect
    sub.on_subscribe = on_subscribe
    sub.on_message = on_message
    sub.connect(broker_host, broker_port, keepalive=60)
    sub.loop_start()

    pub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    pub.connect(broker_host, broker_port, keepalive=60)
    pub.loop_start()

    latencies_ms = []
    fragment_counts = []
    sent_bytes = 0
    verified = 0

    try:
        if not sub_ready.wait(timeout=5.0):
            raise RuntimeError("MQTT subscriber failed to subscribe in time")

        for update_id, (_cid_lbl, blob) in enumerate(updates):
            chunks = chunk_bytes(blob, CHUNK_PAYLOAD)
            expected_digest = hashlib.sha256(blob).digest()
            total_chunks = len(chunks)
            ev = threading.Event()
            with lock:
                done_events[update_id] = ev

            t0 = time.perf_counter()
            for seq, chunk in enumerate(chunks):
                hdr = struct.pack(FRAME_HDR_FMT, update_id, seq, total_chunks)
                info = pub.publish(f"{topic_prefix}/{update_id}", hdr + chunk, qos=1)
                info.wait_for_publish(timeout=10.0)
            if not ev.wait(timeout=30.0):
                raise RuntimeError(f"MQTT reassembly timed out for update {update_id}")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if digests.get(update_id) == expected_digest:
                verified += 1
            else:
                raise RuntimeError(f"MQTT integrity check failed for update {update_id}")

            latencies_ms.append(elapsed_ms)
            fragment_counts.append(total_chunks)
            sent_bytes += len(blob)
    finally:
        pub.loop_stop()
        pub.disconnect()
        sub.loop_stop()
        sub.disconnect()

    total_time_s = sum(latencies_ms) / 1000.0
    sent_kb = sent_bytes / 1024.0
    radio_energy = profile_iot_radio(ledger.total_wire_bytes, mtu_bytes=MTU_BYTES)["radio_energy_mj"]

    return {
        "transport": f"MQTT QoS1 ({broker_host}:{broker_port}, 102B app chunks)",
        "updates": len(updates),
        "verified": verified,
        "sent_uplink_kb": round(sent_kb, 2),
        "total_fragments": sum(fragment_counts),
        "received_fragments": received_chunks,
        "avg_fragments": round(float(np.mean(fragment_counts)), 1),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "total_time_ms": round(sum(latencies_ms), 2),
        "throughput_kb_s": round(sent_kb / max(1e-9, total_time_s), 2),
        "ledger": ledger,
        "sim_radio_energy_mj": round(radio_energy, 2),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL Constrained Transport Benchmark")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "synthetic"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--top-k", type=float, default=0.20)
    parser.add_argument("--broker-host", type=str, default=os.environ.get("MQTT_BROKER_HOST", "127.0.0.1"))
    parser.add_argument("--broker-port", type=int, default=int(os.environ.get("MQTT_BROKER_PORT", "1883")))
    return parser.parse_args()


def main():
    args = parse_args()
    mosquitto_up = is_mosquitto_running(args.broker_host, args.broker_port)
    print(
        f"Mosquitto broker on {args.broker_host}:{args.broker_port}: "
        f"{'detected (using MQTT QoS1)' if mosquitto_up else 'not running (using aiocoap CoAP/UDP loopback)'}"
    )

    print(f"Generating {args.clients} real zlib-compressed, encrypted, ML-DSA-65-signed updates on {args.dataset.upper()} (α={args.alpha})...")
    (float32_updates, f32_ledger), (aq_updates, aq_ledger) = prepare_updates(
        dataset=args.dataset, alpha=args.alpha, num_clients=args.clients, top_k_ratio=args.top_k
    )

    rows = []
    for arch_name, ups, ledger in [
        ("Float32+zlib (X25519 + ML-DSA-65)", float32_updates, f32_ledger),
        ("AQ-PQFL (ML-KEM + Top-K + INT8 + ML-DSA-65)", aq_updates, aq_ledger),
    ]:
        if mosquitto_up:
            print(f"Sending {arch_name} ({sum(len(b) for _, b in ups)/1024:.2f} KB across {sum(len(chunk_bytes(b)) for _, b in ups)} 102B app-layer MQTT chunks)...")
            r = run_mqtt_benchmark(ups, ledger, args.broker_host, args.broker_port)
        else:
            print(f"Sending {arch_name} ({sum(len(b) for _, b in ups)/1024:.2f} KB across {sum(len(chunk_bytes(b)) for _, b in ups)} 102B app-layer CoAP chunks)...")
            r = asyncio.run(run_coap_benchmark(ups, ledger))
        r["architecture"] = arch_name
        rows.append(r)

    with open("transport_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Architecture",
                "Transport",
                "Updates Verified",
                "Sent Uplink (KB)",
                "Total 102B App Chunks",
                "Avg Chunks/Update",
                "Mean Latency (ms)",
                "P95 Latency (ms)",
                "Total Time (ms)",
                "Throughput (KB/s)",
            ]
            + ACCOUNTING_CSV_COLUMNS
            + ["Sim 250kbps Energy (mJ)"]
        )
        for r in rows:
            writer.writerow(
                [
                    r["architecture"],
                    r["transport"],
                    f"{r['verified']}/{r['updates']}",
                    r["sent_uplink_kb"],
                    r["total_fragments"],
                    r["avg_fragments"],
                    r["mean_latency_ms"],
                    r["p95_latency_ms"],
                    r["total_time_ms"],
                    r["throughput_kb_s"],
                ]
                + r["ledger"].as_kb_row()
                + [r["sim_radio_energy_mj"]]
            )

    print("\n" + "=" * 144)
    print(
        f"{'Architecture':<44} | {'Ver':>4} | {'Chunks':>6} | {'Mean ms':>8} | {'TP KB/s':>7} | "
        f"{'Up KB':>7} | {'Down KB':>8} | {'KEM KB':>6} | {'DSA KB':>6} | {'AEAD KB':>7} | {'Total KB':>8}"
    )
    print("-" * 144)
    for r in rows:
        l = r["ledger"].as_kb_dict()
        print(
            f"{r['architecture']:<44} | {r['verified']:>1d}/{r['updates']:<2d} | {r['total_fragments']:>6d} | "
            f"{r['mean_latency_ms']:>8.2f} | {r['throughput_kb_s']:>7.2f} | {l['uplink_kb']:>7.2f} | "
            f"{l['downlink_kb']:>8.2f} | {l['kem_kb']:>6.2f} | {l['dsa_kb']:>6.2f} | {l['aead_kb']:>7.2f} | {l['total_kb']:>8.2f}"
        )
    print("=" * 144)

    lat_cut = (1.0 - rows[1]["mean_latency_ms"] / rows[0]["mean_latency_ms"]) * 100.0
    frag_cut = (1.0 - rows[1]["total_fragments"] / rows[0]["total_fragments"]) * 100.0
    print(f"AQ-PQFL reduces real loopback uplink latency by {lat_cut:.1f}% and 102B app-layer chunks by {frag_cut:.1f}%.")

    plot_transport_results(rows, args.dataset, args.alpha, args.clients)
    print("Saved transport_summary.csv and transport_results.png")


if __name__ == "__main__":
    main()
