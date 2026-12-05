#!/usr/bin/env python3
"""
fetch_data_V1.py
Download the full LUTSeg dataset (Hugging Face) into data/LUTSeg and write a
data manifest (source, licence, revision, SHA-256 per file) for all datasets in data/.

Run on your own computer (Hugging Face is not reachable from the cloud workspace):
    pip install huggingface_hub
    python fetch_data_V1.py                 # download LUTSeg + write manifest
    python fetch_data_V1.py --manifest-only # only (re)write manifest
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

SOURCES = {
    "LUTSeg": {"url": "https://huggingface.co/datasets/ksanchez84/LUTSeg",
               "licence": "CC BY 4.0", "revision": None},
    "LUTSeg_examples": {"url": "https://github.com/carlosh93/TiSage (LUTSeg/examples)",
                        "licence": "CC BY 4.0",
                        "revision": "e60de980f5cd737d4539dc3a953818a35b0465f2"},
    "WoundTissue": {"url": "https://github.com/akabircs/WoundTissue",
                    "licence": "CC BY-NC-SA 4.0",
                    "revision": "557d2f431769f002876776c3693b7a4c49286964"},
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_lutseg() -> str:
    from huggingface_hub import snapshot_download, HfApi
    rev = HfApi().dataset_info("ksanchez84/LUTSeg").sha  # pin the exact revision used
    snapshot_download(repo_id="ksanchez84/LUTSeg", repo_type="dataset",
                      revision=rev, local_dir=str(DATA / "LUTSeg"))
    return rev


def write_manifest() -> Path:
    out = BASE / "outputs" / "data_manifest_V1.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds, meta in SOURCES.items():
        root = DATA / ds
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and ".cache" not in p.parts:
                rows.append({"dataset": ds, "file": str(p.relative_to(DATA)),
                             "bytes": p.stat().st_size, "sha256": sha256(p),
                             "source": meta["url"], "revision": meta["revision"] or "",
                             "licence": meta["licence"]})
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Manifest: {len(rows)} files -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-only", action="store_true")
    a = ap.parse_args()
    if not a.manifest_only:
        rev = download_lutseg()
        SOURCES["LUTSeg"]["revision"] = rev
        print(f"LUTSeg downloaded at revision {rev}")
    write_manifest()
