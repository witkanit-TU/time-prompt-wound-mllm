#!/usr/bin/env python3
"""
smoke_one_model_V1.py
Run smoke_test_V2 for ONE model without editing the config (default config_V8.yaml; choose with --config).
The API key is typed at a hidden prompt, lives only in this process, and is never written to disk.

    python smoke_one_model_V1.py gemini
    python smoke_one_model_V1.py chatgpt
    python smoke_one_model_V1.py claude
    python smoke_one_model_V1.py gemini --prompt time_structured   # length check; separate *_ts_check lock
    python smoke_one_model_V1.py gemini --dry-run   # mock, no key, no API call, files go to a temp folder

zero_shot lock: outputs/model_lock_<model>_only_V2.yaml (merge all 3 with merge_model_locks_V1.py).
time_structured lock: outputs/model_lock_<model>_ts_check_V2.yaml (never merged).
Transient errors (429/5xx/529, timeout, connection) are retried up to 4 times (10, 20, 40, 80 s + jitter);
every attempt is logged. Permanent errors are not retried.
Calls go through run_pilot_V3 providers; finish_reason and token usage are printed and logged.
"""
import argparse
import json
import getpass
import os
import sys
import tempfile
import time
from pathlib import Path

import run_pilot_V3 as rp3
import smoke_test_V2 as st

KEY_ENV = {"gemini": "GOOGLE_API_KEY", "chatgpt": "OPENAI_API_KEY", "claude": "ANTHROPIC_API_KEY"}

ap = argparse.ArgumentParser()
ap.add_argument("model", choices=sorted(KEY_ENV))
ap.add_argument("--config", default="config_V8.yaml", help="file name in this folder, or a full path")
ap.add_argument("--prompt", choices=["zero_shot", "time_structured"], default="zero_shot")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
base = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp(prefix="smoke_dry_")) if a.dry_run else None

LOCK_NAME = f"model_lock_{a.model}_{'only' if a.prompt == 'zero_shot' else 'ts_check'}_V2.yaml"
st.rp = rp3
MAX_RETRIES = 4
log_path = None  # set by load_one


def attempt(m, system, prompt, img, mime):
    """one_call + retry of transient errors; failed attempts that are retried get their own log row."""
    for k in range(MAX_RETRIES + 1):
        res, transient = one_call(m, system, prompt, img, mime)
        if res["ok"] or not transient or k == MAX_RETRIES:
            return {**res, "n_attempts": k + 1}
        wait = rp3.backoff_s(k)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"model": m["name"], "attempt": f"transient_{k + 1}",
                                "temperature": m.get("temperature"), "top_p": m.get("top_p"), **res}) + "\n")
        print(f"transient error, retry {k + 1}/{MAX_RETRIES} in {wait:.0f} s: {res['error'][:160]}")
        time.sleep(wait)


def one_call(m, system, prompt, img, mime):
    """smoke_test_V2.attempt + prompt name, requested model, full response length and token usage."""
    t0 = st.dt.datetime.now(st.dt.timezone.utc).isoformat()
    head = {"prompt": a.prompt, "model_id_requested": m["model_id"],
            "max_output_tokens": m.get("max_output_tokens"), "query_utc": t0}
    try:
        text, served, finish, usage = rp3.PROVIDERS[m["provider"]](m, system, prompt, img, mime)
    except Exception as e:
        return {"ok": False, **head, "error": f"{type(e).__name__}: {e}"[:1000]}, rp3.is_transient(e)
    print(f"prompt={a.prompt} finish_reason={finish} usage={usage} "
          f"max_output_tokens={m.get('max_output_tokens')} response_chars={len(text)}")
    return {"ok": True, **head, "model_id_served": served, "finish_reason": str(finish),
            "status": rp3.parse_response(text, True, finish)["status"],
            "response_chars": len(text), "usage": usage, "response_head": text[:300]}, False


st.attempt = attempt
real_load = st.yaml.safe_load


def load_one(stream):
    global log_path
    cfg = real_load(stream)
    if isinstance(cfg, dict) and isinstance(cfg.get("models"), list):
        cfg["models"] = [m for m in cfg["models"] if m["name"] == a.model]
        assert len(cfg["models"]) == 1, f"{a.model} not found once in config"
        out = tmp or base / "outputs"
        assert a.prompt in cfg["prompts"], f"{a.prompt} not in config prompts"
        cfg["prompts"] = [a.prompt]
        cfg["paths"]["model_lock"] = str(out / LOCK_NAME)
        if tmp:
            cfg["paths"]["smoke_test_log"] = str(out / "smoke_test_V2.jsonl")
        log_path = base / cfg["paths"]["smoke_test_log"]
    return cfg


st.yaml.safe_load = load_one
key = ""
if not a.dry_run:
    key = getpass.getpass(f"{KEY_ENV[a.model]} (hidden): ").strip()
    if not key:
        sys.exit("No key entered; nothing was sent.")
    os.environ[KEY_ENV[a.model]] = key
sys.argv = ["smoke_test_V2.py", "--config", str(base / a.config)] + (["--dry-run"] if a.dry_run else [])
try:
    st.main()
finally:
    if key:
        # providers may echo a key in an error message: redact it from this run's files
        for p in [base / "outputs" / "smoke_test_V2.jsonl",
                  base / "outputs" / LOCK_NAME]:
            if p.exists():
                t = p.read_text(encoding="utf-8", errors="replace")
                if key in t:
                    p.write_text(t.replace(key, "[REDACTED]"), encoding="utf-8")
                    print(f"Key was found in {p.name} and redacted.")
                else:
                    print(f"Key not present in {p.name}.")
