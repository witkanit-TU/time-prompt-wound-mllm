#!/usr/bin/env python3
"""
merge_model_locks_V1.py
Combine the three single-model smoke-test locks into outputs/model_lock_V2.yaml
(the file run_pilot_V2.py reads). No API calls, no keys.

    python merge_model_locks_V1.py                      # uses config_V8.yaml
    python merge_model_locks_V1.py --config other.yaml

Reads only outputs/model_lock_{chatgpt,claude,gemini}_only_V2.yaml.
Stops without writing if a lock is missing, smoke_ok is not true, model_id, temperature
or top_p differ from the config, the served model does not match the requested one,
the test images differ, or the output already exists.
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent
NAMES = ["chatgpt", "claude", "gemini"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_V8.yaml", help="file name in this folder, or a full path")
    a = ap.parse_args()
    cfg = yaml.safe_load((BASE / a.config).read_text(encoding="utf-8"))
    out = BASE / cfg["paths"]["model_lock"]
    cfg_models = {m["name"]: m for m in cfg["models"]}
    problems, models, images = [], {}, {}

    if sorted(cfg_models) != sorted(NAMES):
        problems.append(f"config models are {sorted(cfg_models)}, expected {NAMES}")
    for n in NAMES:
        p = BASE / "outputs" / f"model_lock_{n}_only_V2.yaml"
        if not p.exists():
            problems.append(f"{n}: {p.name} not found (run smoke_one_model_V1.py {n})")
            continue
        lock = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        e, c = (lock.get("models") or {}).get(n), cfg_models.get(n)
        if e is None or c is None:
            problems.append(f"{n}: no entry in {p.name} or in the config")
            continue
        if e.get("smoke_ok") is not True:
            problems.append(f"{n}: smoke_ok is {e.get('smoke_ok')}")
        for k in ("model_id", "temperature", "top_p"):
            if e.get(k) != c.get(k):
                problems.append(f"{n}: {k} in lock = {e.get(k)!r}, in config = {c.get(k)!r} (re-run smoke test)")
        # a dated suffix (gpt-x-2026-01-01) is fine; a different model (redirect) is not
        if not str(e.get("model_id_served") or "").startswith(str(e.get("model_id"))):
            problems.append(f"{n}: requested {e.get('model_id')} but served {e.get('model_id_served')}")
        models[n], images[n] = e, lock.get("image_used")
    if len(set(images.values())) > 1:
        problems.append(f"locks used different test images: {images}")
    if out.exists():
        problems.append(f"{out.name} already exists; rename it first (not overwritten)")
    if problems:
        sys.exit("NOT merged:\n- " + "\n- ".join(problems))

    lock = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "image_used": images[NAMES[0]], "models": models}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(lock, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Merged {NAMES} -> {out}")


if __name__ == "__main__":
    main()
