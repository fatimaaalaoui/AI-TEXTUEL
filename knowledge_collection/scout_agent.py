"""Knowledge Scout Agent : plan -> collect -> normalize -> score -> dedupe -> validate -> store (graphe LangGraph).

Hors ligne (avant l'application) : constitue le corpus complémentaire pour les notions du référentiel. Les serveurs MCP
sont atteints par l'hôte (middlewares : liste blanche d'outils, schémas, SSRF, quotas, audit, garde de sortie)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from notions import NOTIONS_PATH, load_notions

from .collectors import build_collectors
from .deduplicator import deduplicate
from .knowledge_validator import validate
from .models import KNOWLEDGE_TYPES, KnowledgeItem
from .normalizer import to_item
from .query_builder import build_queries
from .quality_scorer import score
from .store import KnowledgeStore



class ScoutState(TypedDict, total=False):
    notion: dict
    types: tuple
    queries: list
    raw: list
    items: list
    kept: list
    stats: dict


def scout_config(cfg: dict, max_calls: int = 50) -> dict:
    """Quotas de la collecte hors ligne (beaucoup plus larges que ceux d'une requête étudiante)."""
    cfg = json.loads(json.dumps(cfg))
    cfg["quota"] = {"per_server": max_calls, "total": max_calls * 20}
    for s in cfg.get("servers", {}).values():
        s["max_calls"] = max_calls
        s["max_output_chars"] = max(s.get("max_output_chars", 4000), 12000)
    return cfg


class KnowledgeScout:
    def __init__(self, host, store: KnowledgeStore | None = None, embedder=None, delay: float = 0.0,
                 admit_unknown_license: bool = False, notions: list[dict] | None = None):
        self.host, self.store, self.embedder, self.delay = host, store or KnowledgeStore(), embedder, delay
        self.admit_unknown_license = admit_unknown_license
        self.notions = notions if notions is not None else load_notions()
        self.collectors = build_collectors(host)
        self.graph = self._build_graph()

    # ---- noeuds
    def _plan(self, s: ScoutState):
        return {"queries": build_queries(s["notion"], s["types"], set(self.collectors))}

    def _collect(self, s: ScoutState):
        raw, errors = [], 0
        for q in s["queries"]:
            self.host.new_request()
            try:
                docs = self.collectors[q.source].collect(q, s["notion"])
            except Exception:                                  # noqa: BLE001 - une source en panne n'arrête pas la collecte
                docs, errors = [], errors + 1
            raw += [(d, q) for d in docs]
            if self.delay:
                time.sleep(self.delay)
        return {"raw": raw, "stats": {"queries": len(s["queries"]), "raw": len(raw), "collector_errors": errors}}

    def _normalize(self, s: ScoutState):
        items = [it for d, q in s["raw"] if (it := to_item(d, q, s["notion"], self.notions))]
        for it in items:
            it.scores = score(it, s["notion"], self.embedder)
        return {"items": items}

    def _filter_dedupe_validate(self, s: ScoutState):
        existing = list(self.store.load().values())
        kept, dropped = deduplicate(s["items"], existing)
        rejected = []
        for it, twin in dropped:
            it.validation_status, it.rejection_reason = "rejected", f"duplicate of {twin}"
            rejected.append(it)
        final = []
        for it in kept:
            validate(it, self.admit_unknown_license)
            (rejected if it.validation_status == "rejected" else final).append(it)
        stats = {**s["stats"], "normalized": len(s["items"]), "duplicates": len(dropped),
                 "admitted": sum(i.validation_status == "admitted" for i in final),
                 "needs_review": sum(i.validation_status == "needs_review" for i in final),
                 "rejected": len(rejected)}
        return {"kept": final, "stats": {**stats, "_rejected": rejected}}

    def _store(self, s: ScoutState):
        items = self.store.load()
        rejected = s["stats"].pop("_rejected")
        for it in s["kept"]:
            items[it.knowledge_id] = it
            self.store.save_raw(it)
        self.store.save(items, rejected)
        s["stats"]["rejected_reasons"] = sorted({(r.rejection_reason or "").split(":")[0] for r in rejected})
        return {"stats": s["stats"]}

    def _build_graph(self):
        g = StateGraph(ScoutState)
        for name, fn in (("plan", self._plan), ("collect", self._collect), ("normalize", self._normalize),
                         ("validate", self._filter_dedupe_validate), ("store", self._store)):
            g.add_node(name, fn)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", lambda s: "collect" if s["queries"] else END)
        g.add_edge("collect", "normalize")
        g.add_conditional_edges("normalize", lambda s: "validate" if s["items"] else END)
        g.add_edge("validate", "store")
        g.add_edge("store", END)
        return g.compile()

    # ---- API
    def select(self, subject: str | None = None, notion: str | None = None, limit: int | None = None) -> list[dict]:
        ns = [n for n in self.notions if (not subject or n["subject"] == subject)
              and (not notion or notion.lower() in (n["name"].lower(), n["id"]))]
        return ns[:limit] if limit else ns

    def run_notion(self, notion: dict, types: tuple = KNOWLEDGE_TYPES) -> dict:
        out: dict[str, Any] = self.graph.invoke({"notion": notion, "types": tuple(types)})
        return {"notion": notion["name"], **{k: v for k, v in (out.get("stats") or {}).items() if not k.startswith("_")}}

    def run(self, notions: list[dict], types: tuple = KNOWLEDGE_TYPES) -> list[dict]:
        report = [self.run_notion(n, types) for n in notions]
        self.store.build_chunks()
        return report
