"""
Builds the N-BaIoT sample used by `--dataset nbaiot`: real traffic from 9 commercial IoT
devices, benign and under 10 Mirai and BASHLITE (gafgyt) attacks.

Downloads the 1.8 GB UCI archive once (or uses the copy in `data/nbaiot`), checks its
SHA-256, and writes `data/nbaiot/sample.npz`. For each device and traffic class it:
  1. drops exact duplicate rows, which are up to 18% of the benign traffic,
  2. splits by time: the first two thirds are for training and the rest for testing, since
     neighbouring rows are computed from overlapping traffic windows,
  3. keeps evenly spaced rows from each part, and
  4. applies a signed log, because raw values reach 1e17.

Needs `bsdtar` for the RAR files: included in macOS, `libarchive-tools` on Debian.

Data: Meidan et al., "N-BaIoT: Network-based Detection of IoT Botnet Attacks Using Deep
Autoencoders", IEEE Pervasive Computing, 2018. https://doi.org/10.24432/C5RC8J (CC BY 4.0)
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/442/detection+of+iot+botnet+attacks+n+baiot.zip"
SHA256 = "64929678b081d8e579a8d7c488cf11cc588403f282d5fb065b4156edbd55de9b"
DATA_DIR = Path("data/nbaiot")
NUM_FEATURES = 115
DEVICES = [
    "Danmini_Doorbell", "Ecobee_Thermostat", "Ennio_Doorbell", "Philips_B120N10_Baby_Monitor",
    "Provision_PT_737E_Security_Camera", "Provision_PT_838_Security_Camera", "Samsung_SNH_1011_N_Webcam",
    "SimpleHome_XCS7_1002_WHT_Security_Camera", "SimpleHome_XCS7_1003_WHT_Security_Camera",
]
CLASSES = [
    "benign", "gafgyt/combo", "gafgyt/junk", "gafgyt/scan", "gafgyt/tcp", "gafgyt/udp",
    "mirai/ack", "mirai/scan", "mirai/syn", "mirai/udp", "mirai/udpplain",
]


def split_rows(raw: bytes, n_train: int, n_test: int) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicates one time-ordered CSV, splits it 2/3 to 1/3 by time, and samples each part."""
    header, *lines = raw.splitlines()
    if header.count(b",") + 1 != NUM_FEATURES:
        raise ValueError(f"Expected {NUM_FEATURES} columns, got {header.count(b',') + 1}")
    rows = list(dict.fromkeys(line for line in lines if line.strip()))  # keeps the first copy
    cut = 2 * len(rows) // 3

    def sample(part: list[bytes], n: int) -> np.ndarray:
        picks = np.linspace(0, len(part) - 1, min(n, len(part))).round().astype(int)
        x = np.array([part[i].split(b",") for i in picks], dtype=np.float64)
        if x.shape[1] != NUM_FEATURES or not np.isfinite(x).all():
            raise ValueError("Malformed row in N-BaIoT CSV")
        return (np.sign(x) * np.log1p(np.abs(x))).astype(np.float32)

    return sample(rows[:cut], n_train), sample(rows[cut:], n_test)


def _read_device(archive: str, device: str, n_train: int, n_test: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
    out = []
    with zipfile.ZipFile(archive) as z:
        members = set(z.namelist())
        out.append((0, *split_rows(z.read(f"{device}/benign_traffic.csv"), n_train, n_test)))
        for botnet in ("gafgyt", "mirai"):
            member = f"{device}/{botnet}_attacks.rar"
            if member not in members:  # two devices have no Mirai traffic
                continue
            with tempfile.NamedTemporaryFile(suffix=".rar") as rar:
                with z.open(member) as src:
                    shutil.copyfileobj(src, rar)
                rar.flush()
                for label, name in enumerate(CLASSES):
                    if name.startswith(f"{botnet}/"):
                        raw = subprocess.run(
                            ["bsdtar", "-xOf", rar.name, f"{name.split('/')[1]}.csv"], capture_output=True, check=True
                        ).stdout
                        out.append((label, *split_rows(raw, n_train, n_test)))
    print(f"  {device}: {len(out)} classes", flush=True)
    return out


def _fetch(archive: Path) -> None:
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(".part")
        print(f"Downloading {URL} (1.8 GB)...")
        with urllib.request.urlopen(URL) as src, open(partial, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        os.replace(partial, archive)
    with open(archive, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{archive} has SHA-256 {digest}, expected {SHA256}")


def main():
    parser = argparse.ArgumentParser(description="Prepare the N-BaIoT sample")
    parser.add_argument("--train-per-class", type=int, default=3000, help="Training rows per device and class")
    parser.add_argument("--test-per-class", type=int, default=500, help="Test rows per device and class")
    parser.add_argument("--workers", type=int, default=4, help="Each needs up to about 1 GB of memory")
    args = parser.parse_args()
    if shutil.which("bsdtar") is None:
        raise SystemExit("bsdtar is required to read the RAR files (Debian: apt-get install libarchive-tools)")

    archive = DATA_DIR / "nbaiot.zip"
    _fetch(archive)
    print(f"Sampling {len(DEVICES)} devices...")
    n = len(DEVICES)
    with ProcessPoolExecutor(args.workers) as pool:
        per_device = list(pool.map(
            _read_device, [str(archive)] * n, DEVICES, [args.train_per_class] * n, [args.test_per_class] * n
        ))

    arrays = {}
    for i, split in enumerate(("train", "test"), 1):
        groups = [(d, g[0], g[i]) for d, device in enumerate(per_device) for g in device]
        arrays[f"{split}_x"] = np.concatenate([x for _, _, x in groups])
        arrays[f"{split}_y"] = np.concatenate([np.full(len(x), label) for _, label, x in groups])
        arrays[f"{split}_device"] = np.concatenate([np.full(len(x), d) for d, _, x in groups])
    out = DATA_DIR / "sample.npz"
    np.savez_compressed(out, **arrays)
    print(f"Saved {out}: {len(arrays['train_y']):,} training and {len(arrays['test_y']):,} test rows")


if __name__ == "__main__":
    main()
