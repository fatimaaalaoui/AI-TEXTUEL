"""Shared integrity checks for acquired documents (no network)."""
import json
import re

TRUNCATION = re.compile(r"\[truncated\]|Content truncated|\[\.\.\.\s*truncated\]", re.I)

def is_truncated(text, meta=None):
    meta = meta or {}
    return bool(meta.get("truncated") or meta.get("incomplete") or TRUNCATION.search(text or ""))

def unwrap_summary(text):
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return text
    if isinstance(value, dict) and isinstance(value.get("summary"), str):
        return value["summary"]
    return text
