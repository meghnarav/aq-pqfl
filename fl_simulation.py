"""
In-process federated training over the real `fl_protocol` messages. Every benchmark script
runs through `run_federation`, so they differ only in their `FederationConfig`.
"""

import copy
import hashlib
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from flwr.common import RecordDict

from accounting import COMPONENT_KEYS, ByteLedger
from fl_protocol import (
    DEFAULT_MAX_UPDATE_NORM,
    POST_QUANTUM,
    ProtocolServer,
    ROTATION_INTERVAL,
    Suite,
    client_round,
    provision_client_identities,
)
from model_and_data import load_federated_dataset
from pqc_crypto import RUN_ID_BYTES, Signer


@dataclass(frozen=True)
class FederationConfig:
    dataset: str = "mnist"
    alpha: float = 0.5
    num_clients: int = 8
    num_rounds: int = 15
    seed: int = 42
    suite: Suite = POST_QUANTUM
    rotation_interval: int | None = ROTATION_INTERVAL
    top_k_ratio: float = 0.20
    quantize_int8: bool = True
    downlink_mode: str = "float32"
    max_update_norm: float = DEFAULT_MAX_UPDATE_NORM
    train_samples: int | None = None
    # An extra participant without a registered key submits `-attack_scale` times the mean
    # honest update every round.
    attack_scale: float | None = None


def shuffle_seed(seed: int, client: int, server_round: int) -> int:
    """Batch-order seed that does not depend on which process trains the client, or when."""
    digest = hashlib.sha256(f"{seed}|{client}|{server_round}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def train_local_client(global_model, loader, epochs: int = 1, lr: float = 0.05, *, seed: int):
    """Trains a copy of `global_model` and returns its change. `seed` fixes the batch order."""
    loader.generator.manual_seed(seed)
    local_model = copy.deepcopy(global_model)
    local_model.train()
    optimizer = torch.optim.SGD(local_model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(local_model(bx), by)
            loss.backward()
            optimizer.step()

    global_state = global_model.state_dict()
    local_state = local_model.state_dict()
    return {k: local_state[k] - global_state[k] for k in global_state}


def evaluate_global(model, test_loader) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for bx, by in test_loader:
            correct += (model(bx).argmax(dim=1) == by).sum().item()
            total += by.size(0)
    return (correct / total) * 100.0


def run_federation(cfg: FederationConfig, on_replies: Callable[[int, dict], None] | None = None) -> dict:
    """
    Runs one experiment. Returns per-round lists (`accuracy`, `verified`, `rejected`,
    `handshakes`, `clipped`), all accepted `update_norms`, the total `ledger`, and `frames`.
    `on_replies(round, replies)` sees each round's client messages exactly as sent.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    data = load_federated_dataset(
        dataset=cfg.dataset, num_clients=cfg.num_clients, alpha=cfg.alpha, seed=cfg.seed,
        max_train_samples=cfg.train_samples,
    )
    model = data["model_fn"]()
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    shapes = {k: tuple(v.shape) for k, v in weights.items()}

    authenticated = cfg.suite.sig_alg is not None
    registry, secret_keys = (
        provision_client_identities(cfg.num_clients, cfg.suite.sig_alg) if authenticated else ({}, {})
    )
    signer = Signer(cfg.suite.sig_alg) if authenticated else None
    run_id = os.urandom(RUN_ID_BYTES)
    server = ProtocolServer(
        trusted_registry=registry, signer=signer, run_id=run_id, suite=cfg.suite,
        rotation_interval=cfg.rotation_interval, max_update_norm=cfg.max_update_norm,
        downlink_mode=cfg.downlink_mode,
    )
    states = {cid: RecordDict() for cid in range(cfg.num_clients)}

    def submit(ins, *, state, client_id, target_id, secret_key, train_fn):
        return client_round(
            ins.parameters.tensors, ins.config, client_state=state, client_id=client_id,
            target_id=target_id, secret_key=secret_key,
            server_public_key=signer.public_key if signer else None, run_id=run_id,
            expected_shapes=shapes, train_fn=train_fn, top_k_ratio=cfg.top_k_ratio,
            quantize_int8=cfg.quantize_int8, suite=cfg.suite, downlink_mode=cfg.downlink_mode,
        )

    participants = [f"p{cid}" for cid in states]
    if cfg.attack_scale is not None:
        participants.append("rogue")
        rogue_state = RecordDict()
        rogue_key = Signer(cfg.suite.sig_alg).export_secret_key() if authenticated else None
        # Impersonate a registered client if identities are checked, otherwise just join.
        rogue_id = "client-0" if authenticated else "rogue"

    history: dict = {k: [] for k in ("accuracy", "verified", "rejected", "handshakes", "clipped", "update_norms")}
    total, frames = ByteLedger(), 0
    for rnd in range(1, cfg.num_rounds + 1):
        sent = server.open_round(rnd, weights, participants)
        honest: list[dict] = []
        replies = {}
        for cid in states:
            def train_fn(received, cid=cid):
                model.load_state_dict(received)
                honest.append(train_local_client(
                    model, data["client_loaders"][cid], epochs=data["local_epochs"], lr=data["lr"],
                    seed=shuffle_seed(cfg.seed, cid, rnd),
                ))
                return honest[-1]

            replies[f"p{cid}"] = submit(
                sent[f"p{cid}"], state=states[cid], client_id=f"client-{cid}", target_id=f"p{cid}",
                secret_key=secret_keys.get(cid), train_fn=train_fn,
            )
        if cfg.attack_scale is not None:
            poison = {k: -cfg.attack_scale * sum(d[k] for d in honest) / len(honest) for k in weights}
            # The rogue replies first, so rejecting it cannot depend on an earlier honest update.
            replies = {"rogue": submit(
                sent["rogue"], state=rogue_state, client_id=rogue_id, target_id="rogue",
                secret_key=rogue_key, train_fn=lambda _: poison,
            ), **replies}

        if on_replies is not None:
            on_replies(rnd, replies)
        deltas, agg_weights, stats = server.close_round(replies)
        weights = server.apply_updates(weights, deltas, agg_weights)
        model.load_state_dict(weights)

        history["accuracy"].append(round(evaluate_global(model, data["test_loader"]), 2))
        for k in ("verified", "rejected", "handshakes", "clipped"):
            history[k].append(stats[k])
        history["update_norms"].extend(stats["update_norms"])
        total.add_entry(stats["ledger"].as_bytes_dict())
        frames += stats["frames"]

    history["ledger"] = total
    history["frames"] = frames
    return history


def _run_indexed(index: int, cfg: FederationConfig) -> tuple[int, dict]:
    return index, run_federation(cfg)


def run_many(configs: list[FederationConfig], workers: int | None = None) -> list[dict]:
    """
    Runs experiments in parallel, one single-threaded process each, and returns results in
    input order. Load the dataset once beforehand so workers do not all download it.
    """
    workers = min(len(configs), workers or max(1, (os.cpu_count() or 2) - 2))
    results: list[dict] = [{}] * len(configs)
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=torch.set_num_threads, initargs=(1,),
    ) as pool:
        futures = [pool.submit(_run_indexed, i, cfg) for i, cfg in enumerate(configs)]
        for done, future in enumerate(as_completed(futures), 1):
            index, result = future.result()
            results[index] = result
            print(f"  [{done}/{len(configs)}] finished run {index + 1}: {result['accuracy'][-1]:.2f}%", flush=True)
    return results


def mean_sd(values) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def mean_ledger(runs: list[dict]) -> ByteLedger:
    return ByteLedger(**{k: round(np.mean([getattr(r["ledger"], k) for r in runs])) for k in COMPONENT_KEYS})


def parse_seeds(raw: str) -> list[int]:
    seeds = [int(s) for s in raw.split(",") if s.strip()]
    if not seeds:
        raise ValueError("At least one seed must be provided")
    return seeds
