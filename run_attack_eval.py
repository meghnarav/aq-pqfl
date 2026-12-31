"""
Impersonation attack: an extra participant without a registered key submits a poisoned
update (`-scale` times the mean honest update) every round.

Three otherwise identical suites run with and without it. Classical signatures stop this
attacker as well as post-quantum ones do; `ML-DSA-65` additionally resists an attacker with
a quantum computer, which this experiment cannot show. It does not cover a registered
client that turns malicious.

Outputs: attack_comparison.csv, attack_comparison.png
"""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np

from accounting import ACCOUNTING_CSV_COLUMNS
from fl_protocol import CLASSICAL, POST_QUANTUM, UNAUTHENTICATED
from fl_simulation import FederationConfig, mean_ledger, mean_sd, output_path, parse_seeds, run_many
from model_and_data import DATASETS, default_clients, load_federated_dataset
from plotting import save, stacked_bytes

SUITES = [
    ("No signatures (X25519)", "No signatures", UNAUTHENTICATED, "#dc2626"),
    ("Classical (X25519 + Ed25519)", "Classical", CLASSICAL, "#64748b"),
    ("Post-quantum (ML-KEM-768 + ML-DSA-65)", "Post-quantum", POST_QUANTUM, "#0d9488"),
]


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL impersonation attack evaluation")
    parser.add_argument("--mode", default="both", choices=["normal", "attack", "both"])
    parser.add_argument("--dataset", default="mnist", choices=DATASETS)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--clients", type=int, default=None, help="Honest clients (default: 8, or 9 for nbaiot)")
    parser.add_argument("--seeds", default="42,123,2026")
    parser.add_argument("--attack-scale", type=float, default=5.0)
    parser.add_argument("--train-samples", type=int, default=None, help="MNIST subset size (default: all 60,000)")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    args.clients = args.clients or default_clients(args.dataset)
    return args


def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    load_federated_dataset(args.dataset, args.clients, args.alpha, seeds[0], args.train_samples)
    scenarios = {"normal": ["normal"], "attack": ["attack"], "both": ["normal", "attack"]}[args.mode]
    cases = [(scenario, *suite) for scenario in scenarios for suite in SUITES]
    configs = [
        FederationConfig(
            dataset=args.dataset, alpha=args.alpha, num_clients=args.clients, num_rounds=args.rounds,
            seed=seed, train_samples=args.train_samples, suite=suite,
            attack_scale=args.attack_scale if scenario == "attack" else None,
        )
        for scenario, _, _, suite, _ in cases
        for seed in seeds
    ]
    print(f"Running {len(configs)} experiments...")
    results = run_many(configs, args.workers)

    rows = []
    for i, (scenario, label, short, _, color) in enumerate(cases):
        runs = results[i * len(seeds): (i + 1) * len(seeds)]
        attempts = args.rounds * len(seeds) if scenario == "attack" else 0
        rows.append({
            "scenario": scenario, "label": label, "short": short, "color": color, "runs": runs,
            "acc": mean_sd([r["accuracy"][-1] for r in runs]), "ledger": mean_ledger(runs),
            "attempts": attempts, "rejected": sum(sum(r["rejected"]) for r in runs),
            "clipped": sum(sum(r["clipped"]) for r in runs),
        })

    with open(output_path(args.dataset, "attack_comparison.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["Scenario", "Suite", "Seeds", "Accuracy Mean (%)", "Accuracy SD (%)",
             "Forged Updates Sent", "Rejected Updates", "Clipped Updates"]
            + ACCOUNTING_CSV_COLUMNS
        )
        for r in rows:
            writer.writerow(
                [r["scenario"], r["label"], len(seeds), round(r["acc"][0], 2), round(r["acc"][1], 2),
                 r["attempts"], r["rejected"], r["clipped"]] + r["ledger"].as_kb_row()
            )
    for r in rows:
        print(
            f"{r['scenario']:<6} | {r['label']:<38} | acc {r['acc'][0]:.2f}±{r['acc'][1]:.2f} | "
            f"rejected {r['rejected']}/{r['attempts']} | clipped {r['clipped']}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Runs that trained identically share one line, so none is hidden behind another.
    curves: dict[tuple, list[dict]] = {}
    for r in rows:
        curves.setdefault(tuple(np.mean([run["accuracy"] for run in r["runs"]], axis=0)), []).append(r)
    for mean, group in curves.items():
        axes[0].plot(
            range(1, args.rounds + 1), mean, color=group[-1]["color"], marker="o", markersize=3.5,
            label="\n".join(f"{r['short']}, {r['scenario']}" for r in group),
        )
    axes[0].set_title(f"Test accuracy (mean of {len(seeds)} seeds)")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)
    stacked_bytes(axes[1], [f"{r['short']}\n{r['scenario']}" for r in rows], [r["ledger"] for r in rows], "Traffic, including forged updates")
    fig.suptitle(f"Unregistered attacker sending -{args.attack_scale:g}x updates: {args.dataset.upper()}, {args.clients} honest clients")
    save(fig, output_path(args.dataset, "attack_comparison.png"))
    print("Saved " + ", ".join(output_path(args.dataset, n) for n in ("attack_comparison.csv", "attack_comparison.png")))


if __name__ == "__main__":
    main()
