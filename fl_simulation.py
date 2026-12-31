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
    # Extra registered clients that sign and encrypt poisoned updates with their own keys.
    insiders: int = 0
    insider_attack: str = "large_flip"
    aggregator: str = "mean"
    assumed_malicious: int = 1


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


def insider_update(honest: list[dict], attack: str) -> dict:
    """
    Poisoned update from an attacker that sees every honest update of the round:
      - `large_flip`: -5x the honest mean. Loud, and limited by L2 clipping.
      - `small_flip`: -0.5x the honest mean. No larger than an honest update, so clipping
        does not touch it (inner product manipulation, Xie et al. 2019).
      - `alie`: honest mean - 1.5 standard deviations per coordinate, which stays within the
        honest spread ("A Little Is Enough", Baruch et al. 2019).
    """
    stacked = {k: torch.stack([d[k] for d in honest]).to(torch.float32) for k in honest[0]}
    if attack in ("large_flip", "small_flip"):
        scale = 5.0 if attack == "large_flip" else 0.5
        return {k: -scale * v.mean(dim=0) for k, v in stacked.items()}
    if attack == "alie":
        return {k: v.mean(dim=0) - 1.5 * v.std(dim=0, correction=0) for k, v in stacked.items()}
    raise ValueError(f"Unknown insider attack: {attack}")


def output_path(dataset: str, name: str) -> str:
    """Result file for a dataset. Only MNIST uses the plain name, so others never replace it."""
    return name if dataset == "mnist" else f"{dataset}_{name}"


def confusion_matrix(model, test_loader) -> np.ndarray:
    """Test-set counts, with true classes as rows and predicted classes as columns."""
    model.eval()
    with torch.no_grad():
        pairs = [(by, model(bx)) for bx, by in test_loader]
    truth, scores = (torch.cat(t) for t in zip(*pairs))
    n = scores.shape[1]
    return torch.bincount(truth * n + scores.argmax(dim=1), minlength=n * n).reshape(n, n).numpy()


def macro_f1(confusion: np.ndarray) -> float:
    """Mean F1 (%) over classes, so a rare class counts as much as a common one."""
    predicted_and_true = confusion.sum(axis=0) + confusion.sum(axis=1)
    return float(np.mean(200.0 * np.diag(confusion) / np.maximum(predicted_and_true, 1)))


def evaluate_global(model, test_loader) -> float:
    """Test accuracy (%)."""
    confusion = confusion_matrix(model, test_loader)
    return float(np.trace(confusion) / confusion.sum() * 100.0)


def run_federation(cfg: FederationConfig, on_replies: Callable[[int, dict], None] | None = None) -> dict:
    """
    Runs one experiment. Returns per-round lists (`accuracy`, `macro_f1`, `verified`, `rejected`,
    `handshakes`, `clipped`), all accepted `update_norms`, the total `ledger`, and `frames`.
    `krum_choices` lists the client Krum chose each round, `insider_selected` counts how
    often that was an insider, and `skipped_rounds` counts rounds with too few updates to aggregate safely.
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
        provision_client_identities(cfg.num_clients + cfg.insiders, cfg.suite.sig_alg) if authenticated else ({}, {})
    )
    signer = Signer(cfg.suite.sig_alg) if authenticated else None
    run_id = os.urandom(RUN_ID_BYTES)
    server = ProtocolServer(
        trusted_registry=registry, signer=signer, run_id=run_id, suite=cfg.suite,
        rotation_interval=cfg.rotation_interval, max_update_norm=cfg.max_update_norm,
        downlink_mode=cfg.downlink_mode, aggregator=cfg.aggregator,
        assumed_malicious=cfg.assumed_malicious,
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
    insider_states = {cfg.num_clients + i: RecordDict() for i in range(cfg.insiders)}
    insider_ids = {f"client-{cid}" for cid in insider_states}
    participants += [f"p{cid}" for cid in insider_states]
    if cfg.attack_scale is not None:
        participants.append("rogue")
        rogue_state = RecordDict()
        rogue_key = Signer(cfg.suite.sig_alg).export_secret_key() if authenticated else None
        # Impersonate a registered client if identities are checked, otherwise just join.
        rogue_id = "client-0" if authenticated else "rogue"

    history: dict = {k: [] for k in ("accuracy", "macro_f1", "verified", "rejected", "handshakes", "clipped", "update_norms")}
    history["krum_choices"] = []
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
        for cid, state in insider_states.items():
            replies[f"p{cid}"] = submit(
                sent[f"p{cid}"], state=state, client_id=f"client-{cid}", target_id=f"p{cid}",
                secret_key=secret_keys.get(cid), train_fn=lambda _: insider_update(honest, cfg.insider_attack),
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
        if server.krum_selected is not None:
            history["krum_choices"].append(stats["verified_cids"][server.krum_selected])
        model.load_state_dict(weights)

        confusion = confusion_matrix(model, data["test_loader"])
        history["accuracy"].append(round(float(np.trace(confusion) / confusion.sum() * 100.0), 2))
        history["macro_f1"].append(round(macro_f1(confusion), 2))
        for k in ("verified", "rejected", "handshakes", "clipped"):
            history[k].append(stats[k])
        history["update_norms"].extend(stats["update_norms"])
        total.add_entry(stats["ledger"].as_bytes_dict())
        frames += stats["frames"]

    history["ledger"] = total
    history["frames"] = frames
    history["confusion"] = confusion
    history["skipped_rounds"] = server.skipped_rounds
    history["insider_selected"] = sum(c in insider_ids for c in history["krum_choices"])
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
