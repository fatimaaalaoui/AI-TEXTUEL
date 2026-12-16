"""Sélection dynamique des outils MCP (T13) : quelles capacités externes appeler pour cette demande ?

Règles transparentes (pas de LLM) ; chaque capacité est une abstraction (« recherche web », « résumé Wikipédia »…)
résolue vers le premier serveur réellement disponible (Brave si une clé existe, sinon DuckDuckGo, etc.)."""
from __future__ import annotations

import re

from seed_concepts import SOURCES

URL_RE = re.compile(r"https?://[^\s)>\]\"']+")
MAX_DOC_CALLS = 2
# bibliothèque de référence par notion (pour la documentation à jour de bibliothèques)
LIB_NAMES = {
    "xgboost": "xgboost", "random_forest": "scikit-learn", "svm": "scikit-learn", "pca": "scikit-learn",
    "clustering": "scikit-learn", "logistic_regression": "scikit-learn", "regularization": "scikit-learn",
    "roc_auc": "scikit-learn", "gradient_descent": "scikit-learn", "langgraph": "langgraph",
    "agentic_rag": "langgraph", "react": "langgraph", "tool_calling": "langchain", "rag": "langchain",
    "mcp": "mcp python sdk", "lora": "peft", "transformer": "transformers", "bert": "transformers",
    "self_attention": "pytorch", "autoencoder": "pytorch", "vae": "pytorch", "gan": "pytorch",
    "lstm": "pytorch", "pytest": "pytest", "asyncio": "python", "decorators": "python", "generators": "python",
    "context_managers": "python", "oop": "python", "hnsw": "qdrant", "sampling": "transformers",
    "tokenization": "transformers", "tfidf": "scikit-learn", "word2vec": "gensim", "als": "pyspark",
}


def _fill(args: dict, **values) -> dict:
    return {k: (v.format(**values) if isinstance(v, str) else v) for k, v in args.items()}


def _call(host, capability: str, why: str, then: dict | None = None, **values) -> dict:
    spec = host.spec(capability)
    c = {"capability": capability, "server": spec["server"], "tool": spec["tool"],
         "args": _fill(spec["args"], **values), "why": why}
    if then:
        c["then"] = then
        c["intermediate"] = True
    return c


def plan_tools(u, plan: dict, host, concepts: dict) -> list[dict]:
    """Publications si demandées (ou mode scientifique) ; documentation si demandée ou URL fournie ; définition
    Wikipédia si demandée ou si l'étudiant est en remédiation ; recherche web, dépôts GitHub et documentation de
    bibliothèques selon l'intention. Toute URL passe ensuite par la garde SSRF et la liste blanche."""
    calls: list[dict] = []
    if host is None or not u.concept_id:
        return calls
    c = concepts[u.concept_id]
    kw = " ".join(c["keywords"].split()[:2])
    intents = set(u.intents)

    if host.has("paper_search") and ("papers" in intents or plan.get("mode") == "scientific"):
        calls.append(_call(host, "paper_search", f"publications sur « {kw} »", query=kw))

    if host.has("doc_fetch"):
        urls = [x for x in URL_RE.findall(u.question)[:MAX_DOC_CALLS]]
        if not urls and "docs" in intents:
            urls = [SOURCES[s][1] for s in c["sources"] if SOURCES[s][2] == "doc"][:1]
        for url in urls:
            calls.append(_call(host, "doc_fetch", f"documentation : {url}", url=url))

    if host.has("wiki_search") and host.has("wiki_summary") and (
            "definition" in intents or plan.get("mode") == "remediation"):
        calls.append(_call(host, "wiki_search", f"définition Wikipédia de « {c['title']} »",
                           then={"capability": "wiki_summary"}, query=c["title"]))

    if host.has("web_search") and "web" in intents:
        q = f"{c['title']} {kw}"
        calls.append(_call(host, "web_search", f"recherche web : {q}", query=q))

    if host.has("github_search_repos") and "repo" in intents:
        q = f"{c['title']} {kw}"
        calls.append(_call(host, "github_search_repos", f"dépôts GitHub : {q}", query=q))

    lib = LIB_NAMES.get(u.concept_id)
    if lib and host.has("library_resolve") and host.has("library_docs") and "library" in intents:
        calls.append(_call(host, "library_resolve", f"documentation à jour de {lib}",
                           then={"capability": "library_docs", "query": c["title"]},
                           name=lib, query=c["title"]))
    return calls
