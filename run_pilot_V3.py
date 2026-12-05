#!/usr/bin/env python3
"""
run_pilot_V3.py  (aligned with IRB package V2)
= run_pilot_V2.py + token usage logged for every call; prompts, sampling, status coding unchanged.
Default config is config_V8.yaml.
Only transient errors (429/5xx/529, timeout, connection, overloaded) are retried; permanent errors
(400/401/403/404, ...) are logged at once and re-run at the next start (resume skips only ok calls).
Rate limits (config V6): each model waits at least models[].min_interval_s between the starts of its
own calls (default pilot.sleep_between_calls_s; call order is still the seeded shuffle). A 429 that is
per-minute/rate is retried with a longer backoff (30/60/120/240 s, or the server's retry delay if longer);
a 429 for a daily/billing quota (per day, insufficient_quota, billing, credit, retry delay > 15 min)
stops that model for the rest of the run: its remaining calls are skipped (not logged) and done at
the next start; the other models carry on.
Send wound images to multimodal LLMs under zero-shot and TIME-structured prompts.

- Pilot: stratified sample (fixed seed) from primary-role datasets; list saved
- Main (--all): every eligible image, primary and secondary (exploratory) role; pilot outputs are reused ONLY if the prompt
  text is unchanged (SHA-256 of system+prompt is part of the resume key), otherwise
  pilot images are re-run automatically
- Every call logs: model version string served, query date/time (UTC), provider,
  thinking mode/effort/budget, temperature, top-p, max tokens (or "default"),
  web_access=off (no tools are ever enabled), image size sent
- Response status: V valid | R refusal/no answer | H hedged/unclear | P parse failure

Usage:
    python run_pilot_V3.py --config config_V8.yaml            # pilot
    python run_pilot_V3.py --config config_V8.yaml --all      # main study
    python run_pilot_V3.py --config config_V8.yaml --dry-run  # mock model, no API calls
    python run_pilot_V3.py --config config_V8.yaml --reparse  # re-code status from raw log only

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


# --------------------------------------------------------------------- usage
USAGE_FIELDS = ["input_tokens", "output_tokens", "thinking_tokens", "output_tokens_incl_thinking",
                "n_thinking_blocks", "thinking_chars"]


def make_usage(inp, out, think, out_incl, n_blocks=None, chars=None) -> dict:
    """output_tokens = as reported by the provider. OpenAI and Anthropic already include
    reasoning/thinking in it; Google does not (thoughts are counted separately).
    output_tokens_incl_thinking is comparable across providers.
    thinking_tokens: 0 = the provider reported 0 (no reasoning); None = not reported.
    n_thinking_blocks / thinking_chars: Anthropic only (None elsewhere). thinking_chars counts visible
    text, which is empty by default on Claude Sonnet 5.5 even when it did think: use blocks/tokens."""
    return dict(zip(USAGE_FIELDS, (inp, out, think, out_incl, n_blocks, chars)))


# -------------------------------------------------------------------- retry
TRANSIENT_HTTP = {429, 500, 502, 503, 504, 529}
TRANSIENT_NAME = re.compile(r"Timeout|APIConnectionError|ConnectError|ConnectionError|ReadError|WriteError|"
                            r"RemoteProtocolError|Overloaded", re.I)


# 429 wording: Google "...requests per day limit exceeded..." / "...per minute...";
# OpenAI "Rate limit reached ... (RPM)" vs code insufficient_quota; Anthropic rate_limit_error "... per minute".
QUOTA_STOP_RE = re.compile(r"per[ _-]?day|PerDay|daily|insufficient_quota|credit balance", re.I)
BILLING_RE = re.compile(r"billing|exceeded your current quota", re.I)
RATE_RE = re.compile(r"per[ _-]?minute|PerMinute|per[ _-]?min\b|\bRPM\b|\bTPM\b|rate limit (?:reached|for|exceeded)|"
                     r"rate_limit_error|requests per second", re.I)
QUOTA_STOP_AFTER_S = 900       # server asks to wait longer than this -> treat as quota, not rate


def retry_after_s(e: Exception) -> float | None:
    """Server-suggested wait: 'Please retry in 5h48m47.9s', retryDelay '37s', or a Retry-After header."""
    msg = str(e)
    m = re.search(r"retry in ((?:\d+(?:\.\d+)?[hms])+)", msg, re.I) or \
        re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]((?:\d+(?:\.\d+)?[hms])+)", msg)
    if m:
        mult = {"h": 3600, "m": 60, "s": 1}
        return sum(float(v) * mult[u] for v, u in re.findall(r"(\d+(?:\.\d+)?)([hms])", m.group(1)))
    try:
        h = getattr(getattr(e, "response", None), "headers", None) or {}
        v = h.get("retry-after")
        return float(v) if v is not None else None
    except (TypeError, ValueError, AttributeError):
        return None


def error_kind(e: Exception) -> str:
    """Order: daily/credit wording -> stop; 429 with server wait > 15 min -> stop; per-minute
    wording -> rate; billing/quota wording -> stop; other 429 -> rate.
    'quota_stop' (daily/billing quota: stop this model for the run) | 'rate_limit' (per-minute:
    retry, long backoff) | 'transient' (5xx/timeout/connection: retry) | 'permanent' (log, move on).
    HTTP status decides when there is one (openai/anthropic: status_code, google-genai: code)."""
    msg = str(e)
    status = getattr(e, "status_code", None)
    if not isinstance(status, int):
        status = getattr(e, "code", None)
    if not isinstance(status, int):
        status = None
    if QUOTA_STOP_RE.search(msg) and (status in (None, 429, 400, 402, 403) or "RESOURCE_EXHAUSTED" in msg):
        return "quota_stop"
    if status == 429 or "RESOURCE_EXHAUSTED" in msg:
        ra = retry_after_s(e)
        if ra is not None and ra > QUOTA_STOP_AFTER_S:
            return "quota_stop"
        if RATE_RE.search(msg):
            return "rate_limit"        # per-minute wording (Google's also mentions billing)
        if BILLING_RE.search(msg):
            return "quota_stop"        # quota/billing with no per-minute hint
        return "rate_limit"            # bare 429
    if status is not None:
        return "transient" if status in TRANSIENT_HTTP else "permanent"
    if isinstance(e, (TimeoutError, ConnectionError)) or "overloaded" in msg.lower():
        return "transient"
    return "transient" if any(TRANSIENT_NAME.search(c.__name__) for c in type(e).__mro__) else "permanent"


def is_transient(e: Exception) -> bool:
    """True if the same call may succeed later in this run (rate limit or transient)."""
    return error_kind(e) in ("rate_limit", "transient")


def backoff_s(attempt: int, kind: str = "transient", server_wait: float | None = None) -> float:
    """transient: 10, 20, 40, 80 s (max 120); rate_limit: 30, 60, 120, 240 s (max 240), or the
    server's retry delay + 1 s if longer; plus up to 3 s jitter."""
    if kind == "rate_limit":
        base = min(240, 30 * 2 ** attempt)
        if server_wait is not None and server_wait <= QUOTA_STOP_AFTER_S:
            base = max(base, server_wait + 1)
    else:
        base = min(120, 10 * 2 ** attempt)
    return base + random.uniform(0, 3)


class Pacer:
    """Minimum interval between the starts of calls to the same model (retries included)."""

    def __init__(self, intervals: dict[str, float]):
        self.iv, self.last = intervals, {}

    def wait(self, name: str) -> float:
        gap = 0.0
        if name in self.last:
            gap = self.iv.get(name, 0.0) - (time.monotonic() - self.last[name])
            if gap > 0:
                time.sleep(gap)
        self.last[name] = time.monotonic()
        return max(gap, 0.0)


# ----------------------------------------------------------------- providers
# every provider returns (text, model_version_served, finish_reason, usage dict)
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
    u = getattr(r, "usage", None)
    det = getattr(u, "completion_tokens_details", None)
    out = getattr(u, "completion_tokens", None)
    usage = make_usage(getattr(u, "prompt_tokens", None), out, getattr(det, "reasoning_tokens", None), out)
    return r.choices[0].message.content or "", getattr(r, "model", m["model_id"]), \
        getattr(r.choices[0], "finish_reason", None), usage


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
    u = getattr(r, "usage", None)
    det = getattr(u, "output_tokens_details", None)
    out = getattr(u, "output_tokens", None)
    tb = [b for b in r.content if getattr(b, "type", "") in ("thinking", "redacted_thinking")]
    usage = make_usage(getattr(u, "input_tokens", None), out, getattr(det, "thinking_tokens", None), out,
                       len(tb), sum(len(getattr(b, "thinking", None) or "") for b in tb))
    return text, r.model, getattr(r, "stop_reason", None), usage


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
    u = getattr(r, "usage_metadata", None)
    out, think = getattr(u, "candidates_token_count", None), getattr(u, "thoughts_token_count", None)
    incl = None if out is None and think is None else (out or 0) + (think or 0)
    usage = make_usage(getattr(u, "prompt_token_count", None), out, think, incl)
    return (r.text or ""), (getattr(r, "model_version", None) or m["model_id"]), finish, usage


def call_mock(m, system, prompt, img, mime):
    """Random but schema-valid answers (plus some R/H/P cases) for pipeline testing."""
    rnd = random.Random(hash((len(img), prompt[:30], time.time_ns())))
    u = rnd.random()
    usage = make_usage(1000, 200, 50, 200)  # fake numbers
    if u < 0.03:
        return "I'm sorry, but I can't provide a medical assessment of this image.", "mock-1", "stop", usage
    if u < 0.06:
        return '{"necrosis_present": "uncertain", "slough_present": true, "debridement_indicated": true}', \
            "mock-1", "stop", usage
    if u < 0.08:
        return '{"necrosis_present": true, "slough_present": ', "mock-1", "length", usage
    nec, slo = rnd.random() < 0.5, rnd.random() < 0.6
    ans = {"time_assessment": None, "necrosis_present": nec, "slough_present": slo,
           "debridement_indicated": nec or slo,
           "debridement_type": "sharp_or_surgical" if nec else ("autolytic_or_enzymatic" if slo else "none"),
           "confidence": rnd.randint(40, 95)}
    return "```json\n" + json.dumps(ans) + "\n```", "mock-1", "stop", usage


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


def strip_trailing_commas(js: str) -> str:
    """Remove a comma that is followed (after optional whitespace) by } or ], outside string
    literals. Nothing else is changed."""
    out, i, n, in_str, esc = [], 0, len(js), False, False
    while i < n:
        ch = js[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
            out.append(ch)
        elif ch == ",":
            j = i + 1
            while j < n and js[j] in " \t\r\n":
                j += 1
            if not (j < n and js[j] in "}]"):
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def parse_response(text: str, api_ok: bool = True, finish: str | None = None,
                   trailing_comma_tolerant: bool = False) -> dict:
    """Return parsed predictions and status V/R/H/P (pre-specified in IRB V2).
    trailing_comma_tolerant (config V7, pre-specified after the pilot, before the main study): if strict
    JSON parsing fails, retry once with trailing commas before } or ] removed; json_repaired = 1 then.
    R: API error/safety block, empty answer, or refusal text without usable JSON
    H: JSON parsed but a required binary field is hedged/null
    P: JSON missing, malformed or truncated, or required field absent/uninterpretable"""
    out = {"status": None, "status_detail": None, "json_repaired": 0}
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
            if trailing_comma_tolerant:
                fixed = strip_trailing_commas(m.group(0))
                if fixed != m.group(0):
                    try:
                        d = json.loads(fixed)
                        out.update(json_repaired=1, status_detail=None)
                    except json.JSONDecodeError:
                        pass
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
    """Pilot: primary role only. --all: primary + secondary (exploratory) images; the
    analysis keeps the two apart (analyze_pilot_V3.py)."""
    labelled = ref["nonviable_present"].notna()
    if use_all:
        return ref[ref["role"].isin(["primary", "secondary"]) & labelled].copy()
    elig = ref[(ref["role"] == "primary") & labelled].copy()
    n, seed = cfg["pilot"]["n_images"], cfg["seed"]
    alloc = (elig["dataset"].value_counts(normalize=True) * n).round().astype(int).clip(lower=1)
    parts = [g.sample(min(len(g), alloc[d]), random_state=seed) for d, g in elig.groupby("dataset")]
    return pd.concat(parts).head(n)


# ---------------------------------------------------------------------- keys
KEY_ENV = {"openai": ["OPENAI_API_KEY"], "anthropic": ["ANTHROPIC_API_KEY"],
           "google": ["GOOGLE_API_KEY", "GEMINI_API_KEY"]}


def ask_keys(providers: set[str], files: list[Path]) -> None:
    """For each provider used in this run whose key is not in the environment, ask for it with a
    hidden prompt and keep it in this process's environment only (never written to disk).
    At exit (also after Ctrl+C or an error), any key that appears in `files` is replaced by [REDACTED]."""
    import atexit
    import getpass
    for prov in sorted(p for p in providers if p in KEY_ENV):
        names = KEY_ENV[prov]
        if not any(os.environ.get(n) for n in names):
            k = getpass.getpass(f"{names[0]} (hidden, not saved): ").strip()
            if not k:
                sys.exit(f"No key entered for {prov}; nothing was sent.")
            os.environ[names[0]] = k
    keys = [os.environ[n] for p in providers if p in KEY_ENV for n in KEY_ENV[p] if len(os.environ.get(n, "")) >= 8]

    def redact() -> None:
        for f in files:
            if f.exists():
                t = f.read_text(encoding="utf-8", errors="replace")
                hit = [k for k in keys if k in t]
                for k in hit:
                    t = t.replace(k, "[REDACTED]")
                if hit:
                    f.write_bytes(t.encode("utf-8"))
                print(f"Key check {f.name}: {'found and redacted' if hit else 'no key present'}")

    atexit.register(redact)


# ---------------------------------------------------------------------- main
def parse_log(raw_path: Path, parsed_path: Path, pilot_ids: set[str],
              current: set[tuple] | None = None, trailing_comma_tolerant: bool = False) -> pd.DataFrame:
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
                 "channel", "sent_width", "sent_height", *USAGE_FIELDS]
    rows = []
    for r in recs.values():
        row = {k: r.get(k) for k in meta_cols}
        row["in_pilot"] = int(r["image_uid"] in pilot_ids)
        row.update(parse_response(r.get("response", ""), r["api_status"] == "ok", r.get("finish_reason"),
                                  trailing_comma_tolerant))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(parsed_path, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_V8.yaml")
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

    tolerant = bool((cfg.get("analysis") or {}).get("json_trailing_comma_tolerant", False))
    if args.reparse:
        df = parse_log(P["raw_jsonl"], P["parsed_csv"], pilot_ids, current, tolerant)
        print(df.groupby(["model_name", "status"]).size().unstack(fill_value=0).to_string())
        print(f"JSON trailing-comma repair {'on' if tolerant else 'off'}: {int(df['json_repaired'].sum())} rows repaired")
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
    if not args.dry_run:
        ask_keys({j[1]["provider"] for j in todo}, [P["raw_jsonl"], P["parsed_csv"]])

    max_side = cfg["pilot"]["max_image_side_px"]
    default_iv = float(cfg["pilot"].get("sleep_between_calls_s") or 0)
    intervals = {m["name"]: float(m["min_interval_s"]) if m.get("min_interval_s") is not None else default_iv
                 for m in models}
    pacer = Pacer({} if args.dry_run else intervals)   # mock calls are not paced
    print("Pacing (min s between starts of calls to the same model): " +
          ", ".join(f"{n}={v:g}" for n, v in intervals.items()) + (" [off in --dry-run]" if args.dry_run else ""))
    stopped: dict[str, str] = {}              # model name -> quota error that stopped it
    skipped = {m["name"]: 0 for m in models}
    with open(P["raw_jsonl"], "a", encoding="utf-8") as fout:
        for i, (row, m, p, k) in enumerate(todo, 1):
            if m["name"] in stopped:
                skipped[m["name"]] += 1
                continue
            img, mime, sent = encode_image(row["image_path"], max_side)
            rec = {"call_key": key(row, m, p, k), "image_uid": row["image_uid"],
                   "model_name": m["name"], "provider": m["provider"],
                   "model_id_requested": m["model_id"], "prompt": p, "prompt_sha": hashes[p],
                   "run": k, "sent_width": sent[0], "sent_height": sent[1], **settings_log(m),
                   "min_interval_s": intervals[m["name"]]}
            for attempt in range(cfg["pilot"]["max_retries"] + 1):
                pacer.wait(m["name"])
                t0 = time.time()
                rec["query_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                try:
                    text, served, finish, usage = PROVIDERS[m["provider"]](m, system, prompts[p], img, mime)
                    rec.update(api_status="ok", response=text, model_id_served=served,
                               finish_reason=str(finish), latency_s=round(time.time() - t0, 2), **usage)
                    rec.pop("error", None)
                    break
                except Exception as e:
                    kind = error_kind(e)
                    rec.update(api_status="error", error=f"{type(e).__name__}: {e}", error_kind=kind)
                    if kind == "quota_stop":
                        stopped[m["name"]] = rec["error"][:300]
                        print(f"  QUOTA ({m['name']}): no more calls to this model in this run: {rec['error'][:160]}")
                        break
                    if kind == "permanent" or attempt == cfg["pilot"]["max_retries"]:
                        break  # permanent, or retries used up: log the error, move on
                    wait = backoff_s(attempt, kind, retry_after_s(e))
                    print(f"  {kind.replace('_', ' ')} ({m['name']}), retry {attempt + 1}/"
                          f"{cfg['pilot']['max_retries']} in {wait:.0f} s: {rec['error'][:120]}")
                    time.sleep(wait)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")

    if stopped:
        print("\nStopped by quota (remaining calls skipped; they run when you start the same command again):")
        for n, err in stopped.items():
            print(f"  {n}: {skipped[n]} calls skipped | {err[:200]}")
    df = parse_log(P["raw_jsonl"], P["parsed_csv"], pilot_ids, current, tolerant)
    print(f"Parsed -> {P['parsed_csv']}")
    print(df.groupby(["model_name", "status"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
