"""Déduplication : doublons exacts (hash du texte normalisé) et quasi-doublons (Jaccard sur des 5-grammes de mots)."""
from __future__ import annotations

import hashlib
import re

from .models import KnowledgeItem

SHINGLE, NEAR = 5, 0.80


def _words(t: str) -> list[str]:
    return re.findall(r"\w+", t.lower())


def shingles(t: str) -> set[str]:
    w = _words(t)
    return {" ".join(w[i:i + SHINGLE]) for i in range(max(1, len(w) - SHINGLE + 1))}


def fingerprint(t: str) -> str:
    return hashlib.sha1(" ".join(_words(t)).encode("utf-8")).hexdigest()


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def deduplicate(items: list[KnowledgeItem], existing: list[KnowledgeItem] | None = None) -> tuple[list[KnowledgeItem], list[tuple[KnowledgeItem, str]]]:
    """Garde, parmi des documents similaires, celui qui a le meilleur score ; renvoie (gardés, [(écarté, id du doublon)])."""
    kept: list[KnowledgeItem] = []
    dropped: list[tuple[KnowledgeItem, str]] = []
    pool = [(e, fingerprint(e.content), shingles(e.content)) for e in (existing or [])]
    for it in sorted(items, key=lambda i: -i.scores.get("S", 0)):
        fp, sh = fingerprint(it.content), shingles(it.content)
        twin = next((e.knowledge_id for e, f, s in pool if f == fp or jaccard(sh, s) >= NEAR), None)
        if twin and twin != it.knowledge_id:
            dropped.append((it, twin))
            continue
        pool.append((it, fp, sh))
        kept.append(it)
    return kept, dropped
