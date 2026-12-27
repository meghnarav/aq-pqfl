"""Shared chart helper for the benchmark scripts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
import numpy as np  # noqa: E402

from accounting import ByteLedger  # noqa: E402

COMPONENTS = (
    ("downlink_kb", "Downlink model", "#94a3b8"),
    ("uplink_kb", "Uplink payload", "#0d9488"),
    ("dsa_kb", "Signatures", "#f59e0b"),
    ("kem_kb", "Key exchange", "#dc2626"),
    ("aead_kb", "Header + AEAD", "#1d4ed8"),
)


def stacked_bytes(ax, labels: list[str], ledgers: list[ByteLedger], title: str) -> None:
    """Stacked bar per experiment showing where its bytes went, with totals on top."""
    x = np.arange(len(ledgers))
    bottom = np.zeros(len(ledgers))
    for field, label, color in COMPONENTS:
        values = np.array([ledger.as_kb_dict()[field] for ledger in ledgers])
        ax.bar(x, values, bottom=bottom, label=label, color=color, edgecolor="white", linewidth=0.5)
        bottom += values
    for i, total in enumerate(bottom):
        ax.text(i, total + bottom.max() * 0.02, f"{total:,.0f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Total traffic, both directions (KB)")
    ax.set_title(title)
    ax.set_ylim(0, bottom.max() * 1.35)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=3, fontsize=7.5)


def save(fig, path: str) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
