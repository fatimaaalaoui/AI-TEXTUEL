"""Base des collecteurs : chacun appelle des capacités MCP de l'hôte (jamais le réseau directement)."""
from __future__ import annotations

import json
import re

from mcp_results import interpret

MAX_RAW_CHARS = 12000


class Collector:
    name = "base"
    needs: tuple[str, ...] = ()

    def __init__(self, host):
        self.host = host
        self.responses = []

    def available(self) -> bool:
        return self.host is not None and all(self.host.has(c) for c in self.needs)

    def call(self, capability: str, **values) -> dict:
        """Appelle une capacité ; renvoie le résultat interprété (champ `empty`), texte brut non tronqué dans `raw_text`."""
        spec = self.host.spec(capability)
        args = {k: (v.format(**values) if isinstance(v, str) else v) for k, v in spec["args"].items()}
        result = interpret(capability, self.host.call(spec["server"], spec["tool"], args))
        self.responses.append({"capability": capability, "args": args, "response": result})
        return result

    @staticmethod
    def body(r: dict) -> str:
        return (r.get("raw_text") or r.get("text") or "")[:MAX_RAW_CHARS]

    @staticmethod
    def usable(r: dict) -> bool:
        return bool(r.get("ok")) and not r.get("empty") and not r.get("blocked")

    def collect(self, query, notion: dict) -> list:          # -> list[RawDoc]
        raise NotImplementedError


def loads(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return None


def md_text(value) -> str:
    """Texte lisible depuis une valeur JSON ou une chaîne."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


ARXIV_ID = re.compile(r"\b(\d{4}\.\d{4,5})(v\d+)?\b")
