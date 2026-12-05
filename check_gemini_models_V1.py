#!/usr/bin/env python3
"""
check_gemini_models_V1.py
Read Gemini model METADATA only (models.get + models.list); never generates content.
The API key is typed at a hidden prompt, lives only in this process, and is never written to disk.

    python check_gemini_models_V1.py

Writes outputs/gemini_models_check_V1.json
"""
import datetime as dt
import getpass
import json
import sys
from pathlib import Path

from google import genai

TARGET = "gemini-3.5-flash"
OUT = Path(__file__).resolve().parent / "outputs" / "gemini_models_check_V1.json"


def info(m) -> dict:
    return {"name": m.name, "version": m.version, "display_name": m.display_name,
            "description": (m.description or "")[:300],
            "supported_actions": m.supported_actions,
            "input_token_limit": m.input_token_limit, "output_token_limit": m.output_token_limit}


def main() -> None:
    key = getpass.getpass("GOOGLE_API_KEY (hidden): ").strip()
    if not key:
        sys.exit("No key entered; nothing was sent.")

    def safe_error(e: Exception) -> str:
        return f"{type(e).__name__}: {e}".replace(key, "[REDACTED]")[:600]

    client = genai.Client(api_key=key)
    res = {"checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "target": TARGET,
           "get": None, "get_error": None, "flash_models": [], "list_error": None}
    try:
        res["get"] = info(client.models.get(model=TARGET))
    except Exception as e:
        res["get_error"] = safe_error(e)
    try:
        res["flash_models"] = [info(m) for m in client.models.list() if "flash" in (m.name or "").lower()]
    except Exception as e:
        res["list_error"] = safe_error(e)

    print(f"\nmodels.get({TARGET}):", json.dumps(res["get"], ensure_ascii=False) if res["get"] else res["get_error"])
    print(f"\nmodels.list, name contains 'flash': {len(res['flash_models'])}", res["list_error"] or "")
    for m in res["flash_models"]:
        print(f"- {m['name']} | version={m['version']} | {m['display_name']} | {m['description'][:100]}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2).replace(key, "[REDACTED]"), encoding="utf-8")
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
