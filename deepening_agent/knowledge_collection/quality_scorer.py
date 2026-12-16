"""Score combiné S = 0.40 R + 0.25 A + 0.20 D + 0.15 Q (coefficients INITIAUX à calibrer ; sécurité et licence sont
des conditions d'admission, pas des composantes du score)."""
from __future__ import annotations

import re

from engine import normalize, tokenize

from .models import KnowledgeItem

W = {"R": 0.40, "A": 0.25, "D": 0.20, "Q": 0.15}
AUTHORITY = {"arxiv": 0.90, "documentation": 0.90, "wikipedia": 0.80, "context7": 0.80, "huggingface": 0.75,
             "github": 0.60, "web": 0.40}
BOILERPLATE = re.compile(r"captcha|enable javascript|cookies? (policy|consent)|access denied|403 forbidden|404 not found|"
                         r"page not found|rate limit|too many requests|no results were found|error retrieving", re.I)


def relevance(item: KnowledgeItem, notion: dict, embedder=None) -> float:
    """R : couverture lexicale du nom de la notion (titre pondéré) + similarité dense si un embedder est fourni."""
    name_tokens = set(tokenize(notion["name"])) or {normalize(notion["name"])}
    text_tokens, title_tokens = set(tokenize(item.content)), set(tokenize(item.title))
    cover = sum((1.0 if t in title_tokens else 0.7 if t in text_tokens else 0.0) for t in name_tokens) / len(name_tokens)
    if embedder is None:
        return round(min(1.0, cover), 4)
    a, b = embedder.embed([f"{notion['name']} {notion['chapter_title']}", item.content[:1500]])
    cos = sum(x * y for x, y in zip(a, b))
    return round(min(1.0, 0.6 * cover + 0.4 * min(1.0, max(0.0, cos) / 0.5)), 4)


def depth(item: KnowledgeItem) -> float:
    words = len(item.content.split())
    has_math = "mathematical" in item.content_types
    has_struct = bool(re.search(r"^#{1,4} |```|^\s*[-*] ", item.content, re.M)) or "practical" in item.content_types
    return round(min(1.0, 0.6 * min(1.0, words / 600) + 0.2 * has_math + 0.2 * has_struct), 4)


def quality(item: KnowledgeItem) -> float:
    t = item.content
    non_space = [c for c in t if not c.isspace()]
    alpha = (sum(c.isalnum() for c in non_space) / len(non_space)) if non_space else 0
    words = re.findall(r"\w+", t.lower())
    diversity = (len(set(words)) / len(words)) if words else 0
    clean = 0.0 if BOILERPLATE.search(t[:2000]) else 1.0
    q = 0.4 * min(1.0, alpha / 0.7) + 0.3 * min(1.0, diversity / 0.4) + 0.3 * clean
    if len(words) >= 50 and diversity < 0.12:           # texte dégénéré (répétitions, remplissage) : plafond bas
        q = min(q, 0.2)
    return round(q, 4)


def score(item: KnowledgeItem, notion: dict, embedder=None) -> dict:
    s = {"R": relevance(item, notion, embedder), "A": AUTHORITY.get(item.source, 0.3), "D": depth(item), "Q": quality(item)}
    s["S"] = round(sum(W[k] * s[k] for k in W), 4)
    return s
