"""
Shared Wire Byte-Accounting Helper for AQ-PQFL Benchmarks.

Guarantees every benchmark CSV and summary table explicitly accounts for all
five traffic components and asserts exact conservation:
    total_wire_bytes == (
        uplink_payload_bytes
        + downlink_model_bytes
        + kem_handshake_bytes
        + dsa_signature_bytes
        + aead_framing_bytes
    )
"""

from dataclasses import dataclass


COMPONENT_KEYS = (
    "uplink_payload_bytes",
    "downlink_model_bytes",
    "kem_handshake_bytes",
    "dsa_signature_bytes",
    "aead_framing_bytes",
)

ACCOUNTING_CSV_COLUMNS = [
    "Uplink Payload (KB)",
    "Downlink Model (KB)",
    "KEM Handshake (KB)",
    "DSA Signature (KB)",
    "AEAD Framing (KB)",
    "Total Wire Data (KB)",
]


def account_round_bytes(
    *,
    uplink_payload_bytes: int,
    downlink_model_bytes: int = 0,
    kem_handshake_bytes: int = 0,
    dsa_signature_bytes: int = 0,
    aead_framing_bytes: int = 0,
) -> dict[str, int]:
    """Validates non-negative byte components and returns exact sum dictionary."""
    entry = {
        "uplink_payload_bytes": int(uplink_payload_bytes),
        "downlink_model_bytes": int(downlink_model_bytes),
        "kem_handshake_bytes": int(kem_handshake_bytes),
        "dsa_signature_bytes": int(dsa_signature_bytes),
        "aead_framing_bytes": int(aead_framing_bytes),
    }
    for k, v in entry.items():
        if v < 0:
            raise ValueError(f"Negative byte count for {k}: {v}")
    total = sum(entry.values())
    entry["total_wire_bytes"] = total
    assert entry["total_wire_bytes"] == (
        entry["uplink_payload_bytes"]
        + entry["downlink_model_bytes"]
        + entry["kem_handshake_bytes"]
        + entry["dsa_signature_bytes"]
        + entry["aead_framing_bytes"]
    )
    return entry


@dataclass
class ByteLedger:
    """Accumulates exact wire byte components across clients and rounds."""

    uplink_payload_bytes: int = 0
    downlink_model_bytes: int = 0
    kem_handshake_bytes: int = 0
    dsa_signature_bytes: int = 0
    aead_framing_bytes: int = 0

    def add(
        self,
        *,
        uplink_payload_bytes: int = 0,
        downlink_model_bytes: int = 0,
        kem_handshake_bytes: int = 0,
        dsa_signature_bytes: int = 0,
        aead_framing_bytes: int = 0,
    ) -> dict[str, int]:
        entry = account_round_bytes(
            uplink_payload_bytes=uplink_payload_bytes,
            downlink_model_bytes=downlink_model_bytes,
            kem_handshake_bytes=kem_handshake_bytes,
            dsa_signature_bytes=dsa_signature_bytes,
            aead_framing_bytes=aead_framing_bytes,
        )
        self.uplink_payload_bytes += entry["uplink_payload_bytes"]
        self.downlink_model_bytes += entry["downlink_model_bytes"]
        self.kem_handshake_bytes += entry["kem_handshake_bytes"]
        self.dsa_signature_bytes += entry["dsa_signature_bytes"]
        self.aead_framing_bytes += entry["aead_framing_bytes"]
        return entry

    def add_entry(self, entry: dict[str, int]) -> None:
        self.add(
            uplink_payload_bytes=entry["uplink_payload_bytes"],
            downlink_model_bytes=entry["downlink_model_bytes"],
            kem_handshake_bytes=entry["kem_handshake_bytes"],
            dsa_signature_bytes=entry["dsa_signature_bytes"],
            aead_framing_bytes=entry["aead_framing_bytes"],
        )

    @property
    def total_wire_bytes(self) -> int:
        return (
            self.uplink_payload_bytes
            + self.downlink_model_bytes
            + self.kem_handshake_bytes
            + self.dsa_signature_bytes
            + self.aead_framing_bytes
        )

    def as_bytes_dict(self) -> dict[str, int]:
        d = {
            "uplink_payload_bytes": self.uplink_payload_bytes,
            "downlink_model_bytes": self.downlink_model_bytes,
            "kem_handshake_bytes": self.kem_handshake_bytes,
            "dsa_signature_bytes": self.dsa_signature_bytes,
            "aead_framing_bytes": self.aead_framing_bytes,
            "total_wire_bytes": self.total_wire_bytes,
        }
        assert d["total_wire_bytes"] == sum(d[k] for k in COMPONENT_KEYS)
        return d

    def as_kb_row(self) -> list[float]:
        """Returns exact KB values ordered to match ACCOUNTING_CSV_COLUMNS."""
        return [
            round(self.uplink_payload_bytes / 1024.0, 2),
            round(self.downlink_model_bytes / 1024.0, 2),
            round(self.kem_handshake_bytes / 1024.0, 2),
            round(self.dsa_signature_bytes / 1024.0, 2),
            round(self.aead_framing_bytes / 1024.0, 2),
            round(self.total_wire_bytes / 1024.0, 2),
        ]

    def as_kb_dict(self) -> dict[str, float]:
        return {
            "uplink_kb": round(self.uplink_payload_bytes / 1024.0, 2),
            "downlink_kb": round(self.downlink_model_bytes / 1024.0, 2),
            "kem_kb": round(self.kem_handshake_bytes / 1024.0, 2),
            "dsa_kb": round(self.dsa_signature_bytes / 1024.0, 2),
            "aead_kb": round(self.aead_framing_bytes / 1024.0, 2),
            "total_kb": round(self.total_wire_bytes / 1024.0, 2),
        }
