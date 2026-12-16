"""Retrieval hybride : dense (Qdrant) + lexical (TF-IDF) fusionnés par RRF, puis reranking."""
from __future__ import annotations

from engine import DeepeningEngine, MIN_SCORE
from vector_store import QdrantStore

RRF_K = 60


def rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, rid in enumerate(ranking, start=1):
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    """Deux collections Qdrant distinctes :
    - `f1bis_complements` : UNIQUEMENT le corpus externe collecté et validé (pool « external ») ;
    - `f1bis` (référence) : fiches provisoires (pool « provisional ») et supports de cours (pool « course »).
    Les pools sont recherchés séparément (dense + lexical + RRF) puis concaténés ; l'externe validé passe en premier."""

    def __init__(self, engine: DeepeningEngine, store: QdrantStore, reranker, kb_store: QdrantStore | None = None):
        self.engine, self.store, self.reranker = engine, store, reranker
        self.kb_store = kb_store or QdrantStore(store.embedder, collection="f1bis_complements", client=store.client)
        self.records: dict[str, dict] = {}
        self._build()

    @staticmethod
    def _rec(r: dict) -> dict:
        return {"rid": r["rid"], "text": f"{r['title']} {r['text']}",
                "payload": {"subject": r["subject"], "dimension": r["dimension"], "source_type": r["kind"],
                            "concept_id": r["concept_id"]}}

    def _build(self) -> None:
        ref, ext = [], []
        for f in self.engine.fiches:
            self.records[f["id"]] = {"rid": f["id"], "kind": "complement", "origin": "provisional_fiche",
                                     "pool": "provisional", "concept_id": f["concept_id"], "dimension": f["dimension"],
                                     "subject": f["subject"], "title": f["title"], "keywords": f["keywords"],
                                     "text": f["text"], "source_ids": f["source_ids"]}
            ref.append(self.records[f["id"]])
        for c in self.engine.chunks:
            rid = f"COURS:{c['source']}#{c['id']}"
            self.records[rid] = {"rid": rid, "kind": "course", "pool": "course", "concept_id": None, "dimension": "course",
                                 "subject": c["subject"], "title": c["source"], "keywords": "",
                                 "text": c["text"], "source_ids": [], "page": c.get("page")}
            ref.append(self.records[rid])
        for c in self.engine.kb_chunks:
            self.records[c["id"]] = {"rid": c["id"], "kind": "complement", "origin": "collected", "pool": "external",
                                     "concept_id": c["concept_id"], "dimension": c["dimension"], "subject": c["subject"],
                                     "title": f"{c['concept']} — {c['title']}", "keywords": "", "text": c["text"],
                                     "source_ids": [], "url": c["url"], "source": c["source"], "license": c["license"],
                                     "validation_status": c["validation_status"], "source_title": c["title"],
                                     "content_types": c.get("content_types", []), "source_type": c.get("source_type"), "notion_id": c.get("notion_id")}
            ext.append(self.records[c["id"]])
        self.store.index([self._rec(r) for r in ref])
        self.kb_store.index([self._rec(r) for r in ext])

    def _lexical(self, query, subject, top_k, pool: str):
        out = []
        if pool == "provisional":
            out += [(h["id"], h["score"]) for h in self.engine.search_complements(query, subject, None, top_k=top_k, min_score=0.0)]
        elif pool == "course":
            out += [(f"COURS:{h['source']}#{h['id']}", h["score"]) for h in
                    self.engine.search_course(query, subject, top_k=top_k, min_score=0.0)]
        else:
            out += [(h["id"], h["score"]) for h in self.engine.search_collected(query, subject, top_k=top_k, min_score=0.0)]
        return sorted(out, key=lambda x: -x[1])

    def _fuse(self, store, query, sid, subject, pool, pool_size, pools: set[str]) -> list[dict]:
        dense = [d for d in store.search(query, pool_size, subject=sid) if d["rid"] in self.records and self.records[d["rid"]]["pool"] in pools]
        lexical = []
        for p in pools:
            lexical += self._lexical(query, subject, pool_size, p)
        lexical = sorted(lexical, key=lambda x: -x[1])
        dense_s = {d["rid"]: d["dense_score"] for d in dense}
        lex_s = dict(lexical)
        fused = rrf([[d["rid"] for d in dense], [r for r, _ in lexical]])
        dmin = getattr(store.embedder, "min_score", 0.3)
        out = []
        for rid, score in sorted(fused.items(), key=lambda kv: -kv[1]):
            if lex_s.get(rid, 0.0) < MIN_SCORE and dense_s.get(rid, 0.0) < dmin:     # porte de pertinence
                continue
            out.append({**self.records[rid], "fused_score": score,
                        "dense_score": round(dense_s.get(rid, 0.0), 4), "lexical_score": round(lex_s.get(rid, 0.0), 4)})
        return out

    def candidates(self, query: str, subject: str | None = None, pool: int = 20) -> list[dict]:
        sid = self.engine.resolve_subject(subject)
        ext = self._fuse(self.kb_store, query, sid, subject, "external", pool, {"external"})
        ref = self._fuse(self.store, query, sid, subject, "reference", pool, {"provisional", "course"})
        return ext + ref

    def search(self, query: str, subject: str | None = None, top_k: int = 6) -> list[dict]:
        return rerank_by_pool(self.reranker, query, self.candidates(query, subject), top_k)


POOL_QUOTA = {"external": 8, "course": 3, "provisional": 4}


def rerank_by_pool(reranker, query: str, candidates: list[dict], top_k: int | None = None) -> list[dict]:
    """Reranking séparé par pool : un document externe validé n'est pas évincé par une fiche provisoire."""
    out = []
    for pool, quota in POOL_QUOTA.items():
        part = [c for c in candidates if c.get("pool", "provisional" if c["kind"] == "complement" else "course") == pool]
        out += reranker.rerank(query, part, min(quota, top_k) if top_k else quota) if part else []
    return out


class MCPRetriever:
    """Retrieval passant par le client MCP -> serveur de connaissances (architecture : agent -> client MCP -> serveur)."""
    def __init__(self, host, reranker, server: str = "f1bis"):
        self.host, self.reranker, self.server = host, reranker, server

    def candidates(self, query: str, subject: str | None = None, pool: int = 20) -> list[dict]:
        return self.host.call_json(self.server, "search_knowledge", {"query": query, "subject": subject, "pool": pool})
