"""
Malicious insider: registered clients that turn hostile, so their signatures are valid.

Compares uniform FedAvg, trimmed mean, and Krum, all after the same signature checks and L2
clipping, with 8 honest clients (9 for N-BaIoT) plus 1 or 2 insiders. Attacks are in
`fl_simulation.insider_update`; the attacker sees every honest update of the round and
encodes its own like everyone else. The defenses are told the true number of insiders,
which is their best case. "none" has no insiders but keeps the defense on, so it shows what
the defense itself costs.

Outputs: robustness_summary.csv, robustness_results.png
"""

import argparse
import csv
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from fl_protocol import min_updates
from fl_simulation import FederationConfig, mean_sd, output_path, parse_seeds, run_many
from model_and_data import DATASETS, default_clients, load_federated_dataset
from plotting import save

AGGREGATORS = [("mean", "FedAvg", "#64748b"), ("trimmed_mean", "Trimmed mean", "#0d9488"), ("krum", "Krum", "#f59e0b")]
ENCODINGS = [
    ("Float32", {"top_k_ratio": 1.0, "quantize_int8": False}),
    ("Top-K+INT8", {"top_k_ratio": 0.20, "quantize_int8": True}),
]
ATTACKS = ["none", "large_flip", "small_flip", "alie"]


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL malicious insider evaluation")
    parser.add_argument("--dataset", default="mnist", choices=DATASETS)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--clients", type=int, default=None, help="Honest clients (default: 8, or 9 for nbaiot)")
    parser.add_argument("--insiders", default="1,2", help="Comma-separated numbers of insiders")
    parser.add_argument("--seeds", default="42,123,2026")
    parser.add_argument("--train-samples", type=int, default=None, help="MNIST subset size (default: all 60,000)")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    args.clients = args.clients or default_clients(args.dataset)
    return args


def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    insider_counts = [int(n) for n in args.insiders.split(",")]
    if min(insider_counts) < 1:
        raise ValueError("--insiders must be at least 1; runs without insiders are always included")
    if args.clients < min_updates("krum", max(insider_counts)):
        raise ValueError(f"Krum needs at least {min_updates('krum', max(insider_counts))} honest clients here")
    load_federated_dataset(args.dataset, args.clients, args.alpha, seeds[0], args.train_samples)

    def config(count, encoding, aggregator, attack, seed):
        return FederationConfig(
            dataset=args.dataset, alpha=args.alpha, num_clients=args.clients, num_rounds=args.rounds,
            seed=seed, train_samples=args.train_samples, aggregator=aggregator,
            # FedAvg ignores this, so keep it fixed and run its no-attack baseline only once.
            assumed_malicious=1 if aggregator == "mean" else count,
            insiders=0 if attack == "none" else count,
            insider_attack="large_flip" if attack == "none" else attack, **encoding,
        )

    cases = [
        (count, enc_name, encoding, aggregator, label, attack)
        for count in insider_counts
        for enc_name, encoding in ENCODINGS
        for aggregator, label, _ in AGGREGATORS
        for attack in ATTACKS
    ]
    configs = list(dict.fromkeys(
        config(count, encoding, aggregator, attack, seed)
        for count, _, encoding, aggregator, _, attack in cases for seed in seeds
    ))
    print(f"Running {len(configs)} experiments...")
    results = dict(zip(configs, run_many(configs, args.workers)))

    rows = []
    for count, enc_name, encoding, aggregator, label, attack in cases:
        runs = [results[config(count, encoding, aggregator, attack, seed)] for seed in seeds]
        reference = [results[config(count, encoding, "mean", "none", seed)] for seed in seeds]
        final = [r["accuracy"][-1] for r in runs]
        rows.append({
            "count": count, "encoding": enc_name, "aggregator": aggregator, "label": label, "attack": attack,
            "acc": mean_sd(final), "min": min(final),
            "diff": mean_sd([a - r["accuracy"][-1] for a, r in zip(final, reference)]),
            "rejected": sum(sum(r["rejected"]) for r in runs),
            "clipped": sum(sum(r["clipped"]) for r in runs),
            "selected": 100.0 * sum(r["insider_selected"] for r in runs) / (args.rounds * len(seeds)),
            # Average share of rounds won by each run's most-chosen client.
            "top_share": 100.0 * np.mean([
                Counter(r["krum_choices"]).most_common(1)[0][1] / len(r["krum_choices"]) for r in runs
            ]) if aggregator == "krum" else "",
            "skipped": sum(r["skipped_rounds"] for r in runs),
        })

    with open(output_path(args.dataset, "robustness_summary.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Insiders", "Uplink", "Aggregation", "Attack", "Seeds", "Accuracy Mean (%)", "Accuracy SD (%)",
            "Worst Seed (%)", "vs FedAvg Without Attack (pp)", "Rejected Updates", "Clipped Updates",
            "Rounds Krum Chose an Insider (%)", "Rounds Won by Krum's Top Client (%)", "Skipped Rounds",
        ])
        for r in rows:
            chose = round(r["selected"], 1) if r["aggregator"] == "krum" and r["attack"] != "none" else ""
            writer.writerow([
                r["count"], r["encoding"], r["label"], r["attack"], len(seeds), round(r["acc"][0], 2),
                round(r["acc"][1], 2), round(r["min"], 2), round(r["diff"][0], 2), r["rejected"], r["clipped"],
                chose, round(r["top_share"], 1) if r["aggregator"] == "krum" else "", r["skipped"],
            ])
            print(
                f"{r['count']} insider(s) | {r['encoding']:<10} | {r['label']:<12} | {r['attack']:<10} | "
                f"{r['acc'][0]:6.2f}±{r['acc'][1]:5.2f} | {r['diff'][0]:+7.2f} pp | clipped {r['clipped']:>3} | "
                f"chose insider {chose}"
            )

    fig, axes = plt.subplots(
        len(insider_counts), len(ENCODINGS), figsize=(13, 4 * len(insider_counts)), sharey=True, squeeze=False
    )
    x, width = np.arange(len(ATTACKS)), 0.27
    for i, count in enumerate(insider_counts):
        for j, (enc_name, _) in enumerate(ENCODINGS):
            ax = axes[i][j]
            for k, (aggregator, label, color) in enumerate(AGGREGATORS):
                picked = [r for r in rows if (r["count"], r["encoding"], r["aggregator"]) == (count, enc_name, aggregator)]
                means = [r["acc"][0] for r in picked]
                pos = x + (k - 1) * width
                ax.bar(pos, means, width, yerr=[r["acc"][1] for r in picked], color=color, label=label,
                       capsize=2, error_kw={"linewidth": 0.8})
                for px, mean, r in zip(pos, means, picked):
                    ax.text(px, mean + r["acc"][1] + 1.5, f"{mean:.0f}", ha="center", fontsize=8)
            ax.set_xticks(x, ATTACKS)
            ax.set_ylim(0, 112)
            ax.set_title(f"{enc_name} uplink, {count} insider{'s' if count > 1 else ''}")
            ax.grid(True, axis="y", alpha=0.3)
            ax.set_axisbelow(True)
        axes[i][0].set_ylabel("Final accuracy (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Registered clients sending poisoned updates: {args.dataset.upper()}, {args.clients} honest clients, {len(seeds)} seeds")
    save(fig, output_path(args.dataset, "robustness_results.png"))
    print("Saved " + ", ".join(output_path(args.dataset, n) for n in ("robustness_summary.csv", "robustness_results.png")))


if __name__ == "__main__":
    main()
