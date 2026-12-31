"""
Main AQ-PQFL benchmark: what post-quantum security costs, and what compression saves.

Six configurations run over the same protocol (`fl_protocol.py`), all with signed updates,
signed server broadcasts, and zlib. Pairs that differ in one respect isolate one effect:
  - classical vs. post-quantum with the same compression: the cost of post-quantum crypto
  - post-quantum K=1 vs. K=5: the cost of rekeying every round
  - compressed vs. uncompressed with the same suite: the effect of compression

Outputs: benchmark_summary.csv, benchmark_results.png
"""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np

from accounting import ACCOUNTING_CSV_COLUMNS
from fl_protocol import CLASSICAL, POST_QUANTUM
from fl_simulation import FederationConfig, mean_ledger, mean_sd, output_path, parse_seeds, run_many
from model_and_data import DATASETS, default_clients, load_federated_dataset, print_distribution_summary
from plotting import save, stacked_bytes

FLOAT32 = {"top_k_ratio": 1.0, "quantize_int8": False}
MODES = [
    # (label, chart label, color, config)
    ("Classical K=5, Float32 up, Float32 down", "Classical\nF32/F32", "#64748b", {"suite": CLASSICAL, **FLOAT32}),
    ("Post-quantum K=5, Float32 up, Float32 down", "PQ\nF32/F32", "#0ea5e9", {"suite": POST_QUANTUM, **FLOAT32}),
    ("Post-quantum K=1, Float32 up, Float32 down", "PQ K=1\nF32/F32", "#dc2626",
     {"suite": POST_QUANTUM, "rotation_interval": 1, **FLOAT32}),
    ("AQ-PQFL K=5, Top-K+INT8 up, Float32 down", "AQ-PQFL\nTop-K/F32", "#0d9488", {"suite": POST_QUANTUM}),
    ("Classical K=5, Top-K+INT8 up, INT8 down", "Classical\nTop-K/INT8", "#94a3b8",
     {"suite": CLASSICAL, "downlink_mode": "int8"}),
    ("AQ-PQFL K=5, Top-K+INT8 up, INT8 down", "AQ-PQFL\nTop-K/INT8", "#1d4ed8",
     {"suite": POST_QUANTUM, "downlink_mode": "int8"}),
]


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL byte-budget benchmark")
    parser.add_argument("--dataset", default="mnist", choices=DATASETS)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--clients", type=int, default=None, help="Honest clients (default: 8, or 9 for nbaiot)")
    parser.add_argument("--seeds", default="42,123,2026,1,2,3,4,5,6,7", help="Comma-separated seeds")
    parser.add_argument("--train-samples", type=int, default=None, help="MNIST subset size (default: all 60,000)")
    parser.add_argument("--workers", type=int, default=None, help="Parallel processes (default: CPU count - 2)")
    args = parser.parse_args()
    args.clients = args.clients or default_clients(args.dataset)
    return args


def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    preview = load_federated_dataset(
        dataset=args.dataset, num_clients=args.clients, alpha=args.alpha, seed=seeds[0],
        max_train_samples=args.train_samples,
    )
    print_distribution_summary(
        preview["name"], preview["split"], preview["counts"], preview["stats"], preview["test_samples"]
    )

    configs = [
        FederationConfig(
            dataset=args.dataset, alpha=args.alpha, num_clients=args.clients, num_rounds=args.rounds,
            seed=seed, train_samples=args.train_samples, **overrides,
        )
        for _, _, _, overrides in MODES
        for seed in seeds
    ]
    print(f"\nRunning {len(configs)} experiments ({len(MODES)} configurations x {len(seeds)} seeds)...")
    results = run_many(configs, args.workers)
    runs_by_mode = [results[i * len(seeds): (i + 1) * len(seeds)] for i in range(len(MODES))]

    baseline = np.array([r["accuracy"][-1] for r in runs_by_mode[0]])
    rows = []
    for (label, short, color, _), runs in zip(MODES, runs_by_mode):
        final = np.array([r["accuracy"][-1] for r in runs])
        diff_mean, diff_sd = mean_sd(final - baseline)
        rows.append({
            "label": label, "short": short, "color": color, "runs": runs, "acc": mean_sd(final),
            "f1": mean_sd([r["macro_f1"][-1] for r in runs])[0],
            "diff": diff_mean, "diff_se": diff_sd / len(seeds) ** 0.5,
            "ledger": mean_ledger(runs), "frames": round(np.mean([r["frames"] for r in runs])),
            "clipped": sum(sum(r["clipped"]) for r in runs),
        })

    with open(output_path(args.dataset, "benchmark_summary.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["Configuration", "Seeds", "Accuracy Mean (%)", "Accuracy SD (%)",
             "Macro-F1 Mean (%)", "Paired Diff vs First Row (pp)", "Paired Diff SE (pp)"]
            + ACCOUNTING_CSV_COLUMNS + ["127B Frames (min)", "Clipped Updates"]
        )
        for r in rows:
            writer.writerow(
                [r["label"], len(seeds), round(r["acc"][0], 2), round(r["acc"][1], 2),
                 round(r["f1"], 2), round(r["diff"], 2), round(r["diff_se"], 2)]
                + r["ledger"].as_kb_row() + [r["frames"], r["clipped"]]
            )

    # Share of each class recognized, pooled over seeds.
    recalls = []
    for r in rows:
        confusion = sum(run["confusion"] for run in r["runs"])
        recalls.append(100.0 * np.diag(confusion) / confusion.sum(axis=1))
    with open(output_path(args.dataset, "class_recall.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Class"] + [r["label"] for r in rows])
        for name, values in zip(preview["class_names"], np.transpose(recalls), strict=True):
            writer.writerow([name] + [round(v, 2) for v in values])

    print(f"\n{'Configuration':<44} | {'Acc mean±SD':>12} | {'Paired diff±SE':>14} | {'Total KB':>9} | {'Clipped':>7}")
    for r in rows:
        print(
            f"{r['label']:<44} | {r['acc'][0]:>6.2f}±{r['acc'][1]:<5.2f} | {r['diff']:>+7.2f}±{r['diff_se']:<5.2f}  | "
            f"{r['ledger'].as_kb_dict()['total_kb']:>9.2f} | {r['clipped']:>7d}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    rounds_x = range(1, args.rounds + 1)
    # Classical and post-quantum runs train identically, so only distinct curves are drawn.
    for i, name in ((0, "Float32 up, Float32 down"), (3, "Top-K+INT8 up, Float32 down"), (5, "Top-K+INT8 up, INT8 down")):
        acc = np.array([r["accuracy"] for r in rows[i]["runs"]])
        mean, sd = acc.mean(axis=0), acc.std(axis=0, ddof=1) if len(seeds) > 1 else 0
        axes[0].plot(rounds_x, mean, "--" if i == 5 else "-", marker="o", markersize=3.5, color=rows[i]["color"], label=name)
        axes[0].fill_between(rounds_x, mean - sd, mean + sd, color=rows[i]["color"], alpha=0.12)
    axes[0].set_title(f"Test accuracy by compression (mean ± SD, {len(seeds)} seeds)")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)
    stacked_bytes(axes[1], [r["short"] for r in rows], [r["ledger"] for r in rows], "Traffic (uplink / downlink encoding)")
    fig.suptitle(f"{args.dataset.upper()}, {preview['split']}, {args.clients} clients, {args.rounds} rounds")
    save(fig, output_path(args.dataset, "benchmark_results.png"))
    print("Saved " + ", ".join(output_path(args.dataset, n) for n in ("benchmark_summary.csv", "class_recall.csv", "benchmark_results.png")))


if __name__ == "__main__":
    main()
