"""
Flower (`flwr`) simulation of AQ-PQFL. The protocol is in `fl_protocol.py`; this file
connects it to Flower's `ServerApp` and `ClientApp`.

`Flower Serialized (KB)` is measured from the protobuf messages, separately from the
byte ledger. Client failures never abort training. A run is reproducible for a given
seed and gives the same accuracy as `fl_simulation.run_federation`.

Outputs: flower_summary.csv
"""

import argparse
import csv
import os

import numpy as np
import torch
from flwr.client import Client, ClientApp
from flwr.common import Code, Context, FitIns, FitRes, Status, ndarrays_to_parameters
from flwr.common.serde import recorddict_to_proto
from flwr.compat.common.recorddict_compat import fitins_to_recorddict, fitres_to_recorddict
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.simulation import run_simulation

from accounting import ACCOUNTING_CSV_COLUMNS, ByteLedger
from fl_protocol import (
    DEFAULT_MAX_UPDATE_NORM,
    ProtocolServer,
    ROTATION_INTERVAL,
    _opaque_parameters,
    client_round,
    provision_client_identities,
)
from fl_simulation import evaluate_global, output_path, shuffle_seed, train_local_client
from model_and_data import DATASETS, load_federated_dataset
from pqc_crypto import RUN_ID_BYTES, Signer


def make_fit_res(tensors: list[bytes], num_examples: int) -> FitRes:
    """Builds a client reply holding only `[packet, signature]` plus `kem_ct` on a rekey."""
    return FitRes(
        status=Status(code=Code.OK, message=""),
        parameters=_opaque_parameters(tensors),
        num_examples=num_examples,
        metrics={},
    )


def serialized_fitins_bytes(ins: FitIns) -> int:
    """Protobuf size of a server-to-client message, measured independently of `ByteLedger`."""
    return int(recorddict_to_proto(fitins_to_recorddict(ins, keep_input=True)).ByteSize())


def serialized_fitres_bytes(res: FitRes) -> int:
    """Protobuf size of a client-to-server message, measured independently of `ByteLedger`."""
    return int(recorddict_to_proto(fitres_to_recorddict(res, keep_input=True)).ByteSize())


def _build_client_app(
    dataset: str,
    alpha: float,
    num_clients: int,
    top_k_ratio: float,
    client_secret_keys: dict[int, bytes],
    server_public_key: bytes,
    run_id: bytes,
    seed: int,
    drop: frozenset[tuple[int, int]],
    train_samples: int | None,
    downlink_mode: str,
) -> ClientApp:
    def client_fn(context: Context):
        cid = int(context.node_config["partition-id"])
        data = load_federated_dataset(
            dataset=dataset, num_clients=num_clients, alpha=alpha, seed=seed, max_train_samples=train_samples
        )
        model = data["model_fn"]()
        loader = data["client_loaders"][cid]

        class AQPQFLClient(Client):
            # Unannotated: Ray's pickling does not carry names used only in annotations here.
            def fit(self, ins):
                if (cid, int(ins.config["server_round"])) in drop:
                    raise ConnectionError(f"Simulated dropout of client {cid}")

                def train_fn(weights):
                    model.load_state_dict(weights)
                    return train_local_client(
                        model, loader, epochs=data["local_epochs"], lr=data["lr"],
                        seed=shuffle_seed(seed, cid, int(ins.config["server_round"])),
                    )

                tensors = client_round(
                    ins.parameters.tensors,
                    ins.config,
                    client_state=context.state,
                    client_id=f"client-{cid}",
                    target_id=str(context.node_id),
                    secret_key=client_secret_keys[cid],
                    server_public_key=server_public_key,
                    run_id=run_id,
                    expected_shapes={k: tuple(v.shape) for k, v in model.state_dict().items()},
                    train_fn=train_fn,
                    top_k_ratio=top_k_ratio,
                    downlink_mode=downlink_mode,
                )
                return make_fit_res(tensors, len(loader.dataset))

        return AQPQFLClient()

    return ClientApp(client_fn=client_fn)


def run_flower(
    dataset: str = "mnist",
    alpha: float = 0.5,
    num_clients: int = 6,
    num_rounds: int = 8,
    top_k_ratio: float = 0.20,
    max_update_norm: float = DEFAULT_MAX_UPDATE_NORM,
    seed: int = 42,
    drop: frozenset[tuple[int, int]] = frozenset(),
    output_csv: str | None = "flower_summary.csv",
    train_samples: int | None = None,
    downlink_mode: str = "float32",
):
    """Runs the simulation. `drop` lists `(client, round)` pairs that fail instead of replying."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    init_data = load_federated_dataset(
        dataset=dataset, num_clients=num_clients, alpha=alpha, seed=seed, max_train_samples=train_samples
    )
    eval_model = init_data["model_fn"]()
    test_loader = init_data["test_loader"]
    current = {"weights": eval_model.state_dict()}

    # Trusted orchestrator provisions identities and the run id to clients out of band.
    trusted_registry, client_secret_keys = provision_client_identities(num_clients)
    server_signer = Signer()
    run_id = os.urandom(RUN_ID_BYTES)
    protocol = ProtocolServer(
        trusted_registry=trusted_registry,
        signer=server_signer,
        run_id=run_id,
        max_update_norm=max_update_norm,
        downlink_mode=downlink_mode,
    )
    round_logs: list[dict] = []
    total_ledger = ByteLedger()
    downlink_serialized = {"bytes": 0}

    class AQPQFLFedAvg(FedAvg):
        def configure_fit(self, server_round, parameters, client_manager):
            sampled = [proxy for proxy, _ in super().configure_fit(server_round, parameters, client_manager)]
            broadcasts = protocol.open_round(
                server_round, current["weights"], [proxy.cid for proxy in sampled]
            )
            downlink_serialized["bytes"] = sum(serialized_fitins_bytes(i) for i in broadcasts.values())
            return [(proxy, broadcasts[proxy.cid]) for proxy in sampled]

        def aggregate_fit(self, server_round, results, failures):
            for failure in failures:
                reason = str(failure).split("Message: ")[-1].splitlines()[0][:200]
                print(f"WARNING: client failure in round {server_round}: {reason}")

            serialized = downlink_serialized["bytes"] + sum(serialized_fitres_bytes(r) for _, r in results)
            deltas, weights, stats = protocol.close_round(
                {proxy.cid: fit_res.parameters.tensors for proxy, fit_res in results}
            )
            current["weights"] = protocol.apply_updates(current["weights"], deltas, weights)
            eval_model.load_state_dict(current["weights"])

            total_ledger.add_entry(stats["ledger"].as_bytes_dict())
            acc = evaluate_global(eval_model, test_loader)
            round_logs.append({
                "round": server_round,
                "accuracy": round(acc, 2),
                "serialized_bytes": serialized,
                **{k: stats[k] for k in (
                    "verified", "sampled", "failures", "rejected", "clipped",
                    "handshakes", "ledger", "frames",
                )},
            })
            return ndarrays_to_parameters([]), {"accuracy": acc}

    def server_fn(context: Context):
        strategy = AQPQFLFedAvg(
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=num_clients,
            min_available_clients=num_clients,
            initial_parameters=ndarrays_to_parameters([]),  # the protocol carries the model
        )
        return ServerAppComponents(
            strategy=strategy,
            config=ServerConfig(num_rounds=num_rounds),
        )

    client_app = _build_client_app(
        dataset=dataset,
        alpha=alpha,
        num_clients=num_clients,
        top_k_ratio=top_k_ratio,
        client_secret_keys=client_secret_keys,
        server_public_key=server_signer.public_key,
        run_id=run_id,
        seed=seed,
        drop=drop,
        train_samples=train_samples,
        downlink_mode=downlink_mode,
    )
    server_app = ServerApp(server_fn=server_fn)

    print(
        f"Starting hardened Flower (flwr) simulation: {dataset.upper()} (α={alpha}), "
        f"{num_clients} clients, {num_rounds} rounds, ML-KEM-768 (K={ROTATION_INTERVAL}), "
        f"mutual ML-DSA-65, L2 clip={max_update_norm}..."
    )
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=num_clients,
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )

    # Single failures are tolerated, but a run where nothing ever verified is a bug, not a result.
    if not any(r["verified"] for r in round_logs):
        raise RuntimeError("No client update was ever verified; see the warnings above")

    if output_csv is not None:
        with open(output_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["Round", "Accuracy (%)", "ML-DSA-65 Verified", "Total Clients", "ML-KEM-768 Handshakes", "Clipped Updates"]
                + ACCOUNTING_CSV_COLUMNS
                + ["127B Frames (min)", "Client Failures", "Rejected Updates", "Flower Serialized (KB)"]
            )
            for r in round_logs:
                writer.writerow(
                    [r["round"], r["accuracy"], r["verified"], r["sampled"], r["handshakes"], r["clipped"]]
                    + r["ledger"].as_kb_row()
                    + [r["frames"], r["failures"], r["rejected"], round(r["serialized_bytes"] / 1024.0, 2)]
                )

    print("\n" + "=" * 136)
    print(
        f"{'Rnd':>3} | {'Acc %':>6} | {'Verified':>8} | {'HS':>2} | {'Fail':>4} | {'Rej':>3} | "
        f"{'Up KB':>7} | {'Down KB':>8} | {'KEM KB':>6} | {'DSA KB':>6} | {'AEAD KB':>7} | {'Total KB':>8} | {'Flower KB':>9}"
    )
    print("-" * 136)
    for r in round_logs:
        l = r["ledger"].as_kb_dict()
        print(
            f"{r['round']:>3d} | {r['accuracy']:>6.2f} | {r['verified']:>3d}/{r['sampled']:<4d} | "
            f"{r['handshakes']:>2d} | {r['failures']:>4d} | {r['rejected']:>3d} | {l['uplink_kb']:>7.2f} | {l['downlink_kb']:>8.2f} | "
            f"{l['kem_kb']:>6.2f} | {l['dsa_kb']:>6.2f} | {l['aead_kb']:>7.2f} | {l['total_kb']:>8.2f} | {r['serialized_bytes'] / 1024.0:>9.2f}"
        )
    print("=" * 136)
    hs_seq = [r["handshakes"] for r in round_logs]
    tl = total_ledger.as_kb_dict()
    print(
        f"Flower simulation complete: final accuracy={round_logs[-1]['accuracy']:.2f}%, "
        f"verified={sum(r['verified'] for r in round_logs)}/{sum(r['sampled'] for r in round_logs)}, "
        f"handshakes_by_round={hs_seq}, total_wire={tl['total_kb']:.2f} KB, "
        f"flower_serialized={sum(r['serialized_bytes'] for r in round_logs) / 1024.0:.2f} KB"
    )
    if output_csv is not None:
        print(f"Saved {output_csv}")
    return round_logs


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL Flower Simulation (Hardened)")
    parser.add_argument("--dataset", type=str, default="mnist", choices=DATASETS)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--clients", type=int, default=6)
    parser.add_argument("--top-k", type=float, default=0.20)
    parser.add_argument("--max-norm", type=float, default=DEFAULT_MAX_UPDATE_NORM)
    parser.add_argument("--train-samples", type=int, default=None, help="Class-balanced MNIST subset (default: all)")
    parser.add_argument("--downlink", choices=["float32", "int8"], default="float32")
    parser.add_argument(
        "--drop",
        type=str,
        default="",
        help="Simulated failures as client:round pairs, e.g. '0:6,2:3'",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_flower(
        dataset=args.dataset,
        output_csv=output_path(args.dataset, "flower_summary.csv"),
        alpha=args.alpha,
        num_clients=args.clients,
        num_rounds=args.rounds,
        top_k_ratio=args.top_k,
        max_update_norm=args.max_norm,
        train_samples=args.train_samples,
        downlink_mode=args.downlink,
        drop=frozenset(
            (int(c), int(r)) for c, r in (pair.split(":") for pair in args.drop.split(",") if pair)
        ),
    )


if __name__ == "__main__":
    main()
