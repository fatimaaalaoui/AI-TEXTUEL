"""Génération automatique des requêtes de collecte : une notion x un type de connaissance x une source."""
from __future__ import annotations

from .models import KNOWLEDGE_TYPES, Query
from .source_router import sources_for

TEMPLATES = {
    "theoretical": "{n} definition properties principle",
    "mathematical": "{n} mathematical derivation objective function",
    "technical": "{n} architecture algorithm how it works",
    "practical": "{n} python implementation example",
    "scientific": "{n} original paper",
    "comparative": "{n} comparison versus alternatives",
    "critical": "{n} limitations pitfalls best practices",
}
SUBJECT_HINT = {"ml": "machine learning", "genai": "deep generative model", "agentic": "LLM agents",
                "nlp": "natural language processing", "genai_text": "large language models", "python": "python"}


def build_queries(notion: dict, types: tuple[str, ...] = KNOWLEDGE_TYPES, available: set[str] | None = None) -> list[Query]:
    """Requêtes adaptées à chaque source : Wikipédia reçoit le nom nu de la notion, Context7 le nom de la bibliothèque
    (géré par son collecteur), les autres reçoivent la requête enrichie du domaine pour lever l'ambiguïté."""
    name, hint = notion["name"], SUBJECT_HINT.get(notion["subject"], "")
    out: list[Query] = []
    for t in types:
        base = TEMPLATES[t].format(n=name)
        for src in sources_for(t, notion["subject"], available):
            if src == "wikipedia":
                text = name
            elif src in ("documentation", "huggingface"):
                text = name
            else:
                text = f"{base} {hint}".strip()
            out.append(Query(src, text, t, notion["id"]))
    return out
