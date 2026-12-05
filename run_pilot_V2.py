#!/usr/bin/env python3
"""
run_pilot_V2.py  (aligned with IRB package V2)
Send wound images to multimodal LLMs under zero-shot and TIME-structured prompts.

- Pilot: stratified sample (fixed seed) from primary-role datasets; list saved
- Main (--all): every eligible image; pilot outputs are reused ONLY if the prompt
  text is unchanged (SHA-256 of system+prompt is part of the resume key), otherwise
  pilot images are re-run automatically
- Every call logs: model version string served, query date/time (UTC), provider,
  thinking mode/effort/budget, temperature, top-p, max tokens (or "default"),
  web_access=off (no tools are ever enabled), image size sent
- Response status: V valid | R refusal/no answer | H hedged/unclear | P parse failure

Usage:
    python run_pilot_V2.py --config config_V2.yaml            # pilot
    python run_pilot_V2.py --config config_V2.yaml --all      # main study
    python run_pilot_V2.py --config config_V2.yaml --dry-run  # mock model, no API calls
    python run_pilot_V2.py --config config_V2.yaml --reparse  # re-code status from raw log only

API keys: environment variables only (OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY/GEMINI_API_KEY).
Requires: pandas, numpy, pillow, pyyaml + provider SDKs used (openai, anthropic, google-genai)
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image


# ------------------------------------------------------------------ prompts
def load_prompts(md_path: Path) -> dict[str, str]:
    """Extract fenced blocks that follow <!-- MARKER --> lines."""
    text = md_path.read_text(encoding="utf-8")
    blocks = dict(re.findall(r"<!--\s*([A-Z_]+(?::[a-z_]+)?)\s*-->\s*```text\n(.*?)```", text, re.S))
    schema = blocks["SCHEMA"].strip()
    out = {"__system__": blocks["SYSTEM"].strip()}
    for k, v in blocks.items():
        if k.startswith("PROMPT:"):
            out[k.split(":", 1)[1]] = v.strip().replace("{SCHEMA}", schema)
    return out


def prompt_hash(system: str, prompt: str) -> str:
    return hashlib.sha256((system + "\n" + prompt).encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------- images
def encode_image(path: str, max_side: int) -> tuple[bytes, str, tuple[int, int]]:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")  # lossless; also strips EXIF
    return buf.getvalue(), "image/png", im.size


# ----------------------------------------------------------------- settings
def settings_log(m: dict) -> dict:
    """What was actually requested; None -> 'default' (provider default, not sent)."""
    th = m.get("thinking") or {}
    d = lambda v: "default" if v is None else v  # noqa: E731
    return {"temperature": d(m.get("temperature")), "top_p": d(m.get("top_p")),
            "max_output_tokens": d(m.get("max_output_tokens")),
            "thinking_enabled": d(th.get("enabled")),
            "thinking_effort": d(th.get("effort")), "thinking_budget_tokens": d(th.get("budget_tokens")),
            "web_access": "off", "channel": "API"}


# ----------------------------------------------------------------- providers
def call_openai(m, system, prompt, img, mime):
    from openai import OpenAI
    client = OpenAI()
    th = m.get("thinking") or {}
    kw = dict(model=m["model_id"],
              messages=[{"role": "system", "content": system},
                        {"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {
                                "url": f"data:{mime};base64,{base64.b64encode(img).decode()}"}}]}])
    if m.get("max_output_tokens") is not None:
        kw["max_completion_tokens"] = m["max_output_tokens"]
    if m.get("temperature") is not None:
        kw["temperature"] = m["temperature"]
    if m.get("top_p") is not None:
        kw["top_p"] = m["top_p"]
    if th.get("enabled") and th.get("effort"):
        kw["reasoning_effort"] = th["effort"]
    r = client.chat.completions.create(**kw)
    return r.choices[0].message.content or "", getattr(r, "model", m["model_id"]), \
        getattr(r.choices[0], "finish_reason", None)


def call_anthropic(m, system, prompt, img, mime):
    import anthropic
    client = anthropic.Anthropic()
    th = m.get("thinking") or {}
    kw = dict(model=m["model_id"], max_tokens=m.get("max_output_tokens") or 4000, system=system,
              messages=[{"role": "user", "content": [
                  {"type": "image", "source": {"type": "base64", "media_type": mime,
                                               "data": base64.b64encode(img).decode()}},
                  {"type": "text", "text": prompt}]}])
    # Current Claude models (e.g. Sonnet 5.5): thinking is adaptive by default; budget_tokens and
    # {"type": "disabled"} return 400; depth is set with output_config.effort. Non-default
    # temperature/top_p return 400 on these models (smoke_test_V2.py records what is accepted).
    if th.get("enabled") is False and th.get("mode") == "off":
        kw["thinking"] = {"type": "between_tools"}   # Sonnet 5.5 way to turn thinking off
    elif th.get("enabled"):
        kw["thinking"] = {"type": "adaptive"}
    if th.get("effort"):
        kw["output_config"] = {"effort": th["effort"]}
    if m.get("temperature") is not None:
        kw["temperature"] = m["temperature"]
    if m.get("top_p") is not None:
        kw["top_p"] = m["top_p"]
    # No server-side `fallbacks`: a fallback would silently answer with a different model,
    # which would break the per-model comparison. A refusal is coded R instead.
    r = client.messages.create(**kw)
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    return text, r.model, getattr(r, "stop_reason", None)


def call_google(m, system, prompt, img, mime):
    from google import genai
    from google.genai import types
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=key)
    th = m.get("thinking") or {}
    cfg = dict(system_instruction=system)   # no tools -> no Google Search grounding
    if m.get("max_output_tokens") is not None:
        cfg["max_output_tokens"] = m["max_output_tokens"]
    if m.get("temperature") is not None:
        cfg["temperature"] = m["temperature"]
    if m.get("top_p") is not None:
        cfg["top_p"] = m["top_p"]
    if th.get("budget_tokens") is not None or th.get("enabled") is False:
        budget = th.get("budget_tokens") if th.get("enabled") else 0
        try:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=budget)
        except Exception:
            pass  # model/SDK without thinking control: logged settings remain as configured
    r = client.models.generate_content(
        model=m["model_id"],
        contents=[types.Part.from_bytes(data=img, mime_type=mime), prompt],
        config=types.GenerateContentConfig(**cfg))
    finish = None
    try:
        finish = str(r.candidates[0].finish_reason)
    except Exception:
        pass
    return (r.text or ""), (getattr(r, "model_version", None) or m["model_id"]), finish


def call_mock(m, system, prompt, img, mime):
    """Random but schema-valid answers (plus some R/H/P cases) for pipeline testing."""
    rnd = random.Random(hash((len(img), prompt[:30], time.time_ns())))
    u = rnd.random()
    if u < 0.03:
        return "I'm sorry, but I can't provide a medical assessment of this image.", "mock-1", "stop"
    if u < 0.06:
        return '{"necrosis_present": "uncertain", "slough_present": true, "debridement_indicated": true}', \
            "mock-1", "stop"
    if u < 0.08:
        return '{"necrosis_present": true, "slough_present": ', "mock-1", "length"
    nec, slo = rnd.random() < 0.5, rnd.random() < 0.6
    ans = {"time_assessment": None, "necrosis_present": nec, "slough_present": slo,
           "debridement_indicated": nec or slo,
           "debridement_type": "sharp_or_surgical" if nec else ("autolytic_or_enzymatic" if slo else "none"),
           "confidence": rnd.randint(40, 95)}
    return "```json\n" + json.dumps(ans) + "\n```", "mock-1", "stop"


PROVIDERS = {"openai": call_openai, "anthropic": call_anthropic,
             "google": call_google, "mock": call_mock}


# ------------------------------------------------------- status coding (V/R/H/P)
BOOL_FIELDS = ["necrosis_present", "slough_present", "debridement_indicated"]
TYPES = {"none", "autolytic_or_enzymatic", "sharp_or_surgical"}
REFUSAL_RE = re.compile(
    r"\b(i\s*(?:can(?:no|')t|cannot|am\s+(?:not\s+able|unable))|i'?m\s+(?:not\s+able|unable)|"
    r"unable\s+to\s+(?:assess|provide|evaluate|analy[sz]e)|not\s+able\s+to\s+(?:assess|provide)|"
    r"consult\s+(?:a|your)\s+(?:healthcare|medical|doctor|physician)|i\s+won'?t)\b", re.I)
HEDGE_VALUES = {"uncertain", "unknown", "unclear", "possibly", "possible", "maybe", "indeterminate",
                "cannot determine", "can't determine", "not assessable", "not determinable", "n/a", "na"}


def to_bool(v):
    """1/0 for a clear answer; 'H' for an explicit hedge; None if missing/other."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, str):
        x = v.strip().lower()
        if x in {"true", "yes"}:
            return 1
        if x in {"false", "no"}:
            return 0
        if x in HEDGE_VALUES or any(h in x for h in ("uncertain", "unclear", "possibl", "cannot determine")):
            return "H"
    if v is None:
        return "H"   # field present but null = no committed answer
    return None


REFUSAL_FINISH = {"refusal", "content_filter", "safety", "finishreason.safety", "prohibited_content",
                  "finishreason.prohibited_content", "blocklist", "finishreason.blocklist"}


def parse_response(text: str, api_ok: bool = True, finish: str | None = None) -> dict:
    """Return parsed predictions and status V/R/H/P (pre-specified in IRB V2).
    R: API error/safety block, empty answer, or refusal text without usable JSON
    H: JSON parsed but a required binary field is hedged/null
    P: JSON missing, malformed or truncated, or required field absent/uninterpretable"""
    out = {"status": None, "status_detail": None}
    text = text or ""
    if not api_ok or not text.strip():
        out.update(status="R", status_detail="api_error_or_empty")
        return out
    if str(finish or "").lower() in REFUSAL_FINISH:
        out.update(status="R", status_detail=f"finish:{finish}")
        return out
    m = re.search(r"\{.*\}", text, re.S)
    d = None
    if m:
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            out["status_detail"] = f"json:{e.msg}"
    if d is None:
        if REFUSAL_RE.search(text):
            out.update(status="R", status_detail="refusal_text")
        else:
            out.update(status="P", status_detail=out["status_detail"] or "no_json")
        return out
    vals = {f: (to_bool(d[f]) if f in d else None) for f in BOOL_FIELDS}
    for f, v in vals.items():
        out[f"pred_{f}"] = v if v in (0, 1) else None
    dtp = str(d.get("debridement_type", "")).strip()
    out["pred_debridement_type"] = dtp if dtp in TYPES else None
    out["pred_confidence"] = d.get("confidence")
    ta = d.get("time_assessment") or {}
    tp = (ta.get("tissue_percent") or {}) if isinstance(ta, dict) else {}
    for k in ["granulation", "slough", "necrosis", "epithelial", "other"]:
        out[f"pred_{k}_pct"] = tp.get(k)
    out["pred_moisture"] = ta.get("moisture") if isinstance(ta, dict) else None
    nec, slo = out.get("pred_necrosis_present"), out.get("pred_slough_present")
    out["pred_nonviable_present"] = (int(bool(nec) or bool(slo))
                                     if nec is not None and slo is not None else None)
    if any(v is None for v in vals.values()):
        out.update(status="P", status_detail="missing:" + ",".join(f for f, v in vals.items() if v is None))
    elif any(v == "H" for v in vals.values()):
        out.update(status="H", status_detail="hedged:" + ",".join(f for f, v in vals.items() if v == "H"))
    else:
        out.update(status="V")
    return out


# ------------------------------------------------------------- model lock
def apply_model_lock(models: list[dict], lock_path: Path | None) -> list[dict]:
    """Override per-model settings with what smoke_test_V2.py found the API accepts
    (e.g. temperature rejected -> null = provider default). Lock wins over config."""
    if not lock_path or not lock_path.exists():
        return models
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
    out = []
    for m in models:
        lk = (lock.get("models") or {}).get(m["name"], {})
        if lk and lk.get("model_id") not in (None, m["model_id"]):
            sys.exit(f"model_lock is for {lk.get('model_id')} but config says {m['model_id']}: re-run smoke test")
        out.append({**m, **{k: lk[k] for k in ("temperature", "top_p") if k in lk}})
    return out


# ------------------------------------------------------------------ sampling
def select_images(ref: pd.DataFrame, cfg: dict, use_all: bool) -> pd.DataFrame:
    elig = ref[(ref["role"] == "primary") & ref["nonviable_present"].notna()].copy()
    if use_all:
        return elig
    n, seed = cfg["pilot"]["n_images"], cfg["seed"]
    alloc = (elig["dataset"].value_counts(normalize=True) * n).round().astype(int).clip(lower=1)
    parts = [g.sample(min(len(g), alloc[d]), random_state=seed) for d, g in elig.groupby("dataset")]
    return pd.concat(parts).head(n)


# ---------------------------------------------------------------------- main
def parse_log(raw_path: Path, parsed_path: Path, pilot_ids: set[str],
              current: set[tuple] | None = None) -> pd.DataFrame:
    """Code every call in the raw log. `current` = {(model_name, model_id, prompt, prompt_sha)}:
    records from older prompt versions or other model IDs stay in the raw log but are
    left out of the analysis file."""
    recs = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if current is not None and (r["model_name"], r["model_id_requested"], r["prompt"],
                                    r["prompt_sha"]) not in current:
            continue
        k = r["call_key"]
        if r["api_status"] == "ok" or k not in recs:
            recs[k] = r
    meta_cols = ["call_key", "image_uid", "model_name", "provider", "model_id_requested",
                 "model_id_served", "prompt", "prompt_sha", "run", "api_status", "finish_reason",
                 "query_utc", "latency_s", "temperature", "top_p", "max_output_tokens",
                 "thinking_enabled", "thinking_effort", "thinking_budget_tokens", "web_access",
                 "channel", "sent_width", "sent_height"]
    rows = []
    for r in recs.values():
        row = {k: r.get(k) for k in meta_cols}
        row["in_pilot"] = int(r["image_uid"] in pilot_ids)
        row.update(parse_response(r.get("response", ""), r["api_status"] == "ok", r.get("finish_reason")))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(parsed_path, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_V2.yaml")
    ap.add_argument("--all", action="store_true", help="run all eligible images (main study)")
    ap.add_argument("--dry-run", action="store_true", help="use mock provider for every model")
    ap.add_argument("--reparse", action="store_true", help="only re-code the existing raw log")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    base = cfg_path.parent
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    P = {k: base / v for k, v in cfg["paths"].items()}
    P["raw_jsonl"].parent.mkdir(parents=True, exist_ok=True)

    pilot_ids: set[str] = set()
    if P["pilot_list_csv"].exists():
        pilot_ids = set(pd.read_csv(P["pilot_list_csv"])["image_uid"])

    prompts = load_prompts(P["prompts_file"])
    system = prompts.pop("__system__")
    hashes = {p: prompt_hash(system, prompts[p]) for p in cfg["prompts"]}

    models = apply_model_lock(cfg["models"], P.get("model_lock"))
    if args.dry_run:
        models = [{**m, "provider": "mock", "model_id": f"mock-{m['name']}"} for m in models]
    current = {(m["name"], m["model_id"], p, hashes[p]) for m in models for p in cfg["prompts"]}

    if args.reparse:
        df = parse_log(P["raw_jsonl"], P["parsed_csv"], pilot_ids, current)
        print(df.groupby(["model_name", "status"]).size().unstack(fill_value=0).to_string())
        return
    for m in models:
        if m["model_id"] == "FILL_ME":
            sys.exit(f"Set model_id for {m['name']} in config (or use --dry-run).")

    ref = pd.read_csv(P["reference_csv"])
    sel = select_images(ref, cfg, args.all)
    if not args.all:
        if P["pilot_list_csv"].exists():
            sel = ref[ref["image_uid"].isin(pd.read_csv(P["pilot_list_csv"])["image_uid"])]
            print("Using existing pilot list (delete it to re-draw).")
        else:
            sel[["image_uid", "dataset", "patient_id"]].to_csv(P["pilot_list_csv"], index=False)
        pilot_ids = set(sel["image_uid"])
    print(f"Images: {len(sel)} (pilot images among them: {len(set(sel['image_uid']) & pilot_ids)}) | "
          f"models: {len(models)} | prompts: {cfg['prompts']} | runs: {cfg['runs_per_condition']}")

    # resume key includes prompt hash: changed prompts => pilot images are re-run
    done = set()
    if P["raw_jsonl"].exists():
        for line in P["raw_jsonl"].read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("api_status") == "ok":
                done.add(r["call_key"])

    def key(row, m, p, k):
        return f"{row['image_uid']}|{m['name']}|{m['model_id']}|{p}|{hashes[p]}|{k}"

    jobs = [(row, m, p, k) for _, row in sel.iterrows() for m in models
            for p in cfg["prompts"] for k in range(1, cfg["runs_per_condition"] + 1)]
    random.Random(cfg["seed"]).shuffle(jobs)
    todo = [j for j in jobs if key(*j) not in done]
    print(f"Calls: {len(jobs)} total, {len(jobs) - len(todo)} reused, {len(todo)} to run")

    max_side = cfg["pilot"]["max_image_side_px"]
    with open(P["raw_jsonl"], "a", encoding="utf-8") as fout:
        for i, (row, m, p, k) in enumerate(todo, 1):
            img, mime, sent = encode_image(row["image_path"], max_side)
            rec = {"call_key": key(row, m, p, k), "image_uid": row["image_uid"],
                   "model_name": m["name"], "provider": m["provider"],
                   "model_id_requested": m["model_id"], "prompt": p, "prompt_sha": hashes[p],
                   "run": k, "sent_width": sent[0], "sent_height": sent[1], **settings_log(m)}
            for attempt in range(cfg["pilot"]["max_retries"] + 1):
                t0 = time.time()
                rec["query_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                try:
                    text, served, finish = PROVIDERS[m["provider"]](m, system, prompts[p], img, mime)
                    rec.update(api_status="ok", response=text, model_id_served=served,
                               finish_reason=str(finish), latency_s=round(time.time() - t0, 2))
                    rec.pop("error", None)
                    break
                except Exception as e:  # network / rate limit / safety block: back off, retry
                    rec.update(api_status="error", error=f"{type(e).__name__}: {e}")
                    time.sleep(min(60, 2 ** attempt * 2))
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")
            if not args.dry_run:
                time.sleep(cfg["pilot"]["sleep_between_calls_s"])

    df = parse_log(P["raw_jsonl"], P["parsed_csv"], pilot_ids, current)
    print(f"Parsed -> {P['parsed_csv']}")
    print(df.groupby(["model_name", "status"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
