"""Reranking des candidats : cross-encoder BGE en production, reranker lexical hors ligne."""
from __future__ import annotations

import os

from engine import normalize, tokenize


class LexicalReranker:
    """Score = 0,5 fusion normalisée + 0,35 couverture des termes de la requête + 0,15 titre/mots-clés."""
    name = "lexical"

    def rerank(self, query: str, hits: list[dict], top_k: int = 6) -> list[dict]:
        q = set(tokenize(query))
        if not hits:
            return []
        top = max(h["fused_score"] for h in hits) or 1.0
        for h in hits:
            body = set(tokenize(h["text"]))
            head = set(tokenize(h.get("title", "") + " " + h.get("keywords", "")))
            cov = len(q & body) / len(q) if q else 0.0
            tit = len(q & head) / len(q) if q else 0.0
            h["rerank_score"] = round(0.5 * h["fused_score"] / top + 0.35 * cov + 0.15 * tit, 4)
        return sorted(hits, key=lambda h: -h["rerank_score"])[:top_k]


class CrossEncoderReranker:
    name = "bge-reranker-v2-m3"

    def __init__(self, model: str = "BAAI/bge-reranker-v2-m3"):
        from sentence_transformers import CrossEncoder   # import paresseux
        self.model = CrossEncoder(model)

    def rerank(self, query: str, hits: list[dict], top_k: int = 6) -> list[dict]:
        if not hits:
            return []
        scores = self.model.predict([(query, h["text"]) for h in hits])
        for h, s in zip(hits, scores):
            h["rerank_score"] = float(s)
        return sorted(hits, key=lambda h: -h["rerank_score"])[:top_k]


def get_reranker(name: str | None = None):
    name = (name or os.getenv("RERANKER", "lexical")).lower()
    if name in ("bge", "cross-encoder", "bge-reranker"):
        return CrossEncoderReranker()
    if name == "lexical":
        return LexicalReranker()
    raise ValueError(f"Reranker inconnu : {name!r} (lexical | bge)")
