"""
Constrained-transport benchmark: sends real client messages in small chunks over loopback.

Each message is what a client sends in round 1: packet, signature, and key-exchange
ciphertext. It is split into 102-byte chunks and sent over CoAP/UDP (`aiocoap`, IPv6), or
MQTT QoS 1 if a broker is running. The receiver reassembles it and returns its SHA-256.

Loopback has no loss, contention, or radio airtime, so latency here reflects message count
and local processing only. With CoAP headers a datagram is larger than its 102-byte chunk
(see `Max CoAP Message (B)`); with IPv6 and UDP headers as well it no longer fits a single
127-byte 802.15.4 frame unless 6LoWPAN compresses or fragments it.

Outputs: transport_summary.csv and transport_results.png over CoAP, or
transport_mqtt_summary.csv and transport_mqtt_results.png over MQTT.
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

import aiocoap
import aiocoap.resource as resource
import matplotlib.pyplot as plt
import numpy as np

from compression import FRAME_PAYLOAD_BYTES as CHUNK_PAYLOAD
from fl_protocol import CLASSICAL, POST_QUANTUM
from fl_simulation import FederationConfig, output_path, run_federation
from model_and_data import DATASETS
from plotting import save


UPDATE_PATH = ("fl", "update")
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
        self.max_message_bytes = 0

    async def render_post(self, request):
        hdr_size = struct.calcsize(FRAME_HDR_FMT)
        update_id, seq, total = struct.unpack(FRAME_HDR_FMT, request.payload[:hdr_size])
        body = request.payload[hdr_size:]
        self.received_chunks += 1
        # CoAP message: 4-byte header, token, options, 1-byte marker, payload. `Site` removes
        # the path options before calling this resource, so they are added back.
        path = aiocoap.Message(code=aiocoap.POST, uri_path=UPDATE_PATH).opt.encode()
        size = 4 + len(request.token) + len(request.opt.encode()) + len(path) + 1 + len(request.payload)
        self.max_message_bytes = max(self.max_message_bytes, size)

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


async def run_coap_benchmark(updates: list[bytes]) -> dict:
    """Sends chunked signed encrypted updates over loopback CoAP/UDP (CON with ACKs)."""
    port = find_free_udp_port()
    root = resource.Site()
    fl_res = FLUpdateResource()
    root.add_resource(UPDATE_PATH, fl_res)

    server_ctx = await aiocoap.Context.create_server_context(
        root, bind=("::1", port), transports=["udp6"]
    )
    client_ctx = await aiocoap.Context.create_client_context(transports=["udp6"])
    uri = f"coap://[::1]:{port}/{'/'.join(UPDATE_PATH)}"

    latencies_ms = []
    fragment_counts = []
    sent_bytes = 0
    verified = 0

    try:
        for update_id, blob in enumerate(updates):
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

    return {
        "transport": "CoAP/UDP loopback",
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
        "max_message_bytes": fl_res.max_message_bytes,
    }


def client_messages(cfg: FederationConfig) -> list[bytes]:
    """The complete uplink message of every client in round 1."""
    captured: list[bytes] = []
    run_federation(cfg, on_replies=lambda _, replies: captured.extend(b"".join(t) for t in replies.values()))
    return captured


def plot_transport_results(rows: list[dict], title: str, path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = [r["architecture"].replace(", ", "\n") for r in rows]
    colors = ["#64748b", "#94a3b8", "#0d9488"]
    for ax, key, fmt, name in (
        (axes[0], "avg_fragments", "{:,.0f}", "102-byte chunks per update"),
        (axes[1], "mean_latency_ms", "{:,.1f} ms", "Mean loopback latency per update (ms)"),
    ):
        bars = ax.bar(labels, [r[key] for r in rows], color=colors)
        ax.bar_label(bars, [fmt.format(r[key]) for r in rows], fontsize=9)
        ax.set_title(name)
        ax.margins(y=0.15)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(title)
    save(fig, path)


def run_mqtt_benchmark(
    updates: list[bytes],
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

        for update_id, blob in enumerate(updates):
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

    return {
        "transport": f"MQTT QoS1 {broker_host}:{broker_port}",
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
        "max_message_bytes": None,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL Constrained Transport Benchmark")
    parser.add_argument("--dataset", type=str, default="mnist", choices=DATASETS)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--top-k", type=float, default=0.20)
    parser.add_argument("--train-samples", type=int, default=None, help="MNIST subset size (default: all 60,000)")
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

    rows = []
    for name, overrides in (
        ("Classical, Float32", {"suite": CLASSICAL, "top_k_ratio": 1.0, "quantize_int8": False}),
        ("Classical, Top-K+INT8", {"suite": CLASSICAL, "top_k_ratio": args.top_k}),
        ("AQ-PQFL, Top-K+INT8", {"suite": POST_QUANTUM, "top_k_ratio": args.top_k}),
    ):
        updates = client_messages(FederationConfig(
            dataset=args.dataset, alpha=args.alpha, num_clients=args.clients, num_rounds=1,
            train_samples=args.train_samples, **overrides,
        ))
        print(f"Sending {len(updates)} updates: {name}...")
        if mosquitto_up:
            row = run_mqtt_benchmark(updates, args.broker_host, args.broker_port)
        else:
            row = asyncio.run(run_coap_benchmark(updates))
        rows.append({**row, "architecture": name})

    # Separate files, so an MQTT run never replaces the published CoAP results.
    prefix = "transport_mqtt" if mosquitto_up else "transport"
    csv_path, png_path = (output_path(args.dataset, f"{prefix}_{n}") for n in ("summary.csv", "results.png"))
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Configuration", "Transport", "Updates Verified", "Sent Uplink (KB)", "Total 102B Chunks",
            "Avg Chunks/Update", "Max CoAP Message (B)", "Mean Latency (ms)", "P95 Latency (ms)", "Throughput (KB/s)",
        ])
        for r in rows:
            writer.writerow([
                r["architecture"], r["transport"], f"{r['verified']}/{r['updates']}", r["sent_uplink_kb"],
                r["total_fragments"], r["avg_fragments"], r["max_message_bytes"], r["mean_latency_ms"],
                r["p95_latency_ms"], r["throughput_kb_s"],
            ])
    for r in rows:
        print(
            f"{r['architecture']:<22} | {r['verified']}/{r['updates']} verified | {r['sent_uplink_kb']:>7.2f} KB | "
            f"{r['total_fragments']:>5d} chunks | {r['mean_latency_ms']:.2f} ms"
        )

    plot_transport_results(rows, f"{rows[0]['transport']}: {args.dataset.upper()}, {args.clients} round-1 updates", png_path)
    print(f"Saved {csv_path} and {png_path}")


if __name__ == "__main__":
    main()
