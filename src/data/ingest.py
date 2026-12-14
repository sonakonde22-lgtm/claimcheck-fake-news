"""Ingestion: download the three LIAR-PLUS splits into data/raw/.

* raw files are immutable: an existing file is never overwritten (use --force);
* downloads retry with exponential back-off;
* every fetch is logged with its SHA-256 hash in data/raw/manifest.csv, so each
  result can be traced to the exact data version.

Run:  python -m src.data.ingest
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.config import load_config, project_path

log = logging.getLogger(__name__)


def _download(url: str, retries: int = 4, timeout: int = 30) -> bytes:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=timeout,
                             headers={"User-Agent": "claimcheck/1.0 (academic project)"})
            r.raise_for_status()
            return r.content
        except requests.RequestException as exc:  # pragma: no cover - network dependent
            if attempt == retries:
                raise
            wait = 2 ** attempt
            log.warning("download failed (%s), retry %d/%d in %ds", exc, attempt, retries, wait)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def fetch(url: str, dest: Path, force: bool = False) -> Path:
    if dest.exists() and not force:
        log.info("cached  %s", dest.name)
        return dest
    content = _download(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    manifest = dest.parent / "manifest.csv"
    row = {"file": dest.name, "url": url, "bytes": len(content),
           "sha256": hashlib.sha256(content).hexdigest(),
           "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    new = not manifest.exists()
    with open(manifest, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    log.info("fetched %s (%d bytes)", dest.name, len(content))
    return dest


def ingest(cfg: dict, force: bool = False) -> list[Path]:
    d = cfg["data"]
    raw = project_path(d["raw_dir"])
    return [fetch(f"{d['base_url']}/{name}", raw / name, force) for name in d["files"].values()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ingest(load_config(a.config), a.force)


if __name__ == "__main__":
    main()
