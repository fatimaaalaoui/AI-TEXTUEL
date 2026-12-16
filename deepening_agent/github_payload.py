"""Décodage local des réponses MCP. Aucune URI reçue n'est ouverte."""
import base64
import json
import re

NOTICE = re.compile(r"^\s*(?:successfully\s+)?downloaded\s+(?:(?:text|binary)\s+)?file\b", re.I)
LIMIT = 200_000


def resources(raw):
    out = []
    for block in raw.content:
        obj = getattr(block, "resource", None)
        if obj is None:
            continue
        entry = {"uri": str(getattr(obj, "uri", "")), "mime": getattr(obj, "mimeType", None)}
        for key in ("text", "blob"):
            value = getattr(obj, key, None)
            if isinstance(value, str):
                entry[key] = value[:LIMIT]
                entry["truncated"] = len(value) > LIMIT
        out.append(entry)
    return out


def unpack(value):
    for _ in range(5):
        if isinstance(value, dict) and set(value) == {"result"}:
            value = value["result"]
        elif isinstance(value, str) and value.lstrip().startswith(("{", "[")):
            try:
                value = json.loads(value)
            except ValueError:
                break
        else:
            break
    return value


def payload(response):
    for value in (response.get("structured"), response.get("raw_text"), response.get("text")):
        value = unpack(value)
        if value is not None and value != "":
            return value


def file_text(response):
    entries = response.get("resources") or [payload(response)]
    if not response.get("resources") and isinstance(entries[0], dict):
        wrapped = entries[0].get("file")
        if isinstance(wrapped, dict):
            entries = [wrapped]
    for obj in entries:
        if isinstance(obj, dict):
            if obj.get("truncated"):
                continue
            text = obj.get("blob") or obj.get("content") or obj.get("text")
            if not isinstance(text, str):
                continue
            if obj.get("blob") or obj.get("encoding") == "base64":
                try:
                    text = base64.b64decode("".join(text.split()), validate=True).decode("utf-8")
                except ValueError:
                    continue
            elif obj.get("encoding") not in (None, "utf-8", "utf8", "text"):
                continue
        else:
            text = obj
        if isinstance(text, str) and NOTICE.match(text) and "\n" in text:
            text = text.split("\n", 1)[1]
        if isinstance(text, str) and text.strip() and not NOTICE.match(text) and "\x00" not in text:
            if len(text) <= LIMIT and not response.get("raw_clipped"):
                return text
    return ""
