"""
Key-rotation sweep: what it costs to rekey every K rounds.

A rekey costs more than the key exchange itself, because the server also signs its new
public key. `Rekey Cost` is the full difference in traffic from never rotating. K=5 is a
policy choice that limits a leaked session key to five rounds of updates; the sweep shows
its price and does not make it an optimum. Training is identical for every K.

Outputs: rotation_sweep.csv, rotation_sweep.png
"""

import argparse
import csv

import matplotlib.pyplot as plt

from accounting import ACCOUNTING_CSV_COLUMNS
from fl_protocol import ROTATION_INTERVAL
from fl_simulation import FederationConfig, output_path, run_many
from model_and_data import DATASETS, default_clients, load_federated_dataset
from plotting import save

INTERVALS: list[int | None] = [1, 2, 5, 10, 20, None]


def parse_args():
    parser = argparse.ArgumentParser(description="AQ-PQFL key-rotation sweep")
    parser.add_argument("--dataset", default="mnist", choices=DATASETS)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--clients", type=int, default=None, help="Honest clients (default: 8, or 9 for nbaiot)")
    parser.add_argument("--downlink", choices=["float32", "int8"], default="int8")
    parser.add_argument("--train-samples", type=int, default=None, help="MNIST subset size (default: all 60,000)")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    args.clients = args.clients or default_clients(args.dataset)
    return args


def main():
    args = parse_args()
    load_federated_dataset(args.dataset, args.clients, args.alpha, 42, args.train_samples)
    configs = [
        FederationConfig(
            dataset=args.dataset, alpha=args.alpha, num_clients=args.clients, num_rounds=args.rounds,
            train_samples=args.train_samples, rotation_interval=k, downlink_mode=args.downlink,
        )
        for k in INTERVALS
    ]
    results = run_many(configs, args.workers)
    if len({tuple(r["accuracy"]) for r in results}) != 1:
        raise RuntimeError("Rotation interval changed training, so byte differences are not comparable")

    static = results[-1]["ledger"].total_wire_bytes
    rows = []
    for k, r in zip(INTERVALS, results):
        extra = r["ledger"].total_wire_bytes - static
        rows.append({
            "k": "static" if k is None else str(k),
            "exposure": f"whole run ({args.rounds})" if k is None else str(min(k, args.rounds)),
            "handshakes": sum(r["handshakes"]), "ledger": r["ledger"], "frames": r["frames"],
            "extra_kb": extra / 1024, "extra_pct": 100 * extra / static,
        })

    with open(output_path(args.dataset, "rotation_sweep.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["K", "Rounds Exposed per Key", "Handshakes", "Rekey Cost vs Static (KB)", "Rekey Cost vs Static (%)"]
            + ACCOUNTING_CSV_COLUMNS + ["127B Frames (min)", "Final Accuracy (%)", "Policy"]
        )
        for r in rows:
            writer.writerow(
                [r["k"], r["exposure"], r["handshakes"], round(r["extra_kb"], 2), round(r["extra_pct"], 2)]
                + r["ledger"].as_kb_row()
                + [r["frames"], results[0]["accuracy"][-1], "default" if r["k"] == str(ROTATION_INTERVAL) else ""]
            )
    for r in rows:
        print(
            f"K={r['k']:<6} | exposed {r['exposure']:<14} | {r['handshakes']:>3d} handshakes | "
            f"+{r['extra_kb']:>7.2f} KB (+{r['extra_pct']:.2f}%) | total {r['ledger'].as_kb_dict()['total_kb']:.2f} KB"
        )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = ["#0d9488" if r["k"] == str(ROTATION_INTERVAL) else "#64748b" for r in rows]
    bars = ax.bar([r["k"] for r in rows], [r["extra_kb"] for r in rows], color=colors)
    ax.bar_label(bars, [f"{r['extra_kb']:.0f} KB\n+{r['extra_pct']:.1f}%" for r in rows], fontsize=8)
    ax.margins(y=0.18)
    ax.set_xlabel("Rounds per key (K); default highlighted")
    ax.set_ylabel("Extra traffic vs. never rotating (KB)")
    ax.set_title(f"Cost of rekeying: {args.dataset.upper()}, {args.clients} clients, {args.rounds} rounds, {args.downlink} downlink")
    ax.grid(True, axis="y", alpha=0.3)
    save(fig, output_path(args.dataset, "rotation_sweep.png"))
    print("Saved " + ", ".join(output_path(args.dataset, n) for n in ("rotation_sweep.csv", "rotation_sweep.png")))


if __name__ == "__main__":
    main()
