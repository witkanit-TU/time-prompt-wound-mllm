#!/usr/bin/env python3
"""
smoke_test_V2.py
One call per model (zero-shot prompt, one reference image) BEFORE the pilot, to:
  1. confirm the API key, model ID and image input work
  2. record the exact model version string the API serves
  3. test whether the configured temperature / top_p are accepted;
     if the API rejects them, retry with the provider default and record that
Writes:
  outputs/model_lock_V2.yaml   settings actually used (run_pilot_V2.py applies them)
  outputs/smoke_test_V2.jsonl  raw log of every attempt (kept for the CRF / TRIPOD-LLM)
Smoke-test answers are NOT used in any analysis.

Usage:  python smoke_test_V2.py --config config_V2.yaml [--dry-run]
Cost: 3-6 calls in total.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import pandas as pd
import yaml

import run_pilot_V2 as rp

PARAM_ERR = re.compile(r"temperature|top_p|top-p|sampling|unsupported (?:value|parameter)|"
                       r"not supported|does not support|invalid.*param", re.I)


def attempt(m, system, prompt, img, mime):
    t0 = dt.datetime.now(dt.timezone.utc).isoformat()
    try:
        text, served, finish = rp.PROVIDERS[m["provider"]](m, system, prompt, img, mime)
        return {"ok": True, "query_utc": t0, "model_id_served": served, "finish_reason": str(finish),
                "status": rp.parse_response(text, True, finish)["status"], "response_head": text[:300]}
    except Exception as e:
        return {"ok": False, "query_utc": t0, "error": f"{type(e).__name__}: {e}"[:1000]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_V2.yaml")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    base = cfg_path.parent
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    P = {k: base / v for k, v in cfg["paths"].items()}
    P["model_lock"].parent.mkdir(parents=True, exist_ok=True)

    prompts = rp.load_prompts(P["prompts_file"])
    system = prompts.pop("__system__")
    prompt = prompts[cfg["prompts"][0]]
    ref = pd.read_csv(P["reference_csv"])
    row = ref[ref["role"] == "primary"].iloc[0]          # any one eligible image
    img, mime, _ = rp.encode_image(row["image_path"], cfg["pilot"]["max_image_side_px"])

    lock = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "image_used": row["image_uid"],
            "models": {}}
    with open(P["smoke_test_log"], "a", encoding="utf-8") as log:
        for m in cfg["models"]:
            mm = {**m, "provider": "mock", "model_id": f"mock-{m['name']}"} if args.dry_run else m
            res = attempt(mm, system, prompt, img, mime)
            used = {"temperature": m.get("temperature"), "top_p": m.get("top_p")}
            note = "configured sampling accepted"
            if not res["ok"] and PARAM_ERR.search(res.get("error", "")) and \
                    (m.get("temperature") is not None or m.get("top_p") is not None):
                log.write(json.dumps({"model": m["name"], "attempt": "configured", **used, **res}) + "\n")
                used = {"temperature": None, "top_p": None}
                res = attempt({**mm, **used}, system, prompt, img, mime)
                note = "configured temperature/top_p rejected -> provider default used"
            log.write(json.dumps({"model": m["name"], "attempt": "final", **used, **res}) + "\n")
            lock["models"][m["name"]] = {"model_id": m["model_id"], **used,
                                         "model_id_served": res.get("model_id_served"),
                                         "smoke_ok": res["ok"], "smoke_status": res.get("status"),
                                         "note": note if res["ok"] else f"FAILED: {res.get('error')}"}
            print(f"{m['name']:8s} ok={res['ok']} served={res.get('model_id_served')} "
                  f"temperature={'default' if used['temperature'] is None else used['temperature']} "
                  f"status={res.get('status')}  {lock['models'][m['name']]['note'][:120]}")

    if all(v["smoke_ok"] for v in lock["models"].values()):
        P["model_lock"].write_text(yaml.safe_dump(lock, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"\nAll models OK. Lock written -> {P['model_lock']}")
    else:
        print("\nAt least one model failed - lock NOT written. Fix the error above and re-run.")


if __name__ == "__main__":
    main()
