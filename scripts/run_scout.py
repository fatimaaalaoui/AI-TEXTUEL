"""Lance le Knowledge Scout (collecte hors ligne). Exemples :
  python scripts/run_scout.py --dry-run --notion XGBoost                # affiche seulement les requêtes
  python scripts/run_scout.py --notion XGBoost --types theoretical practical
  python scripts/run_scout.py --subject ml --limit 5 --delay 1.0
Les clés (BRAVE_API_KEY, GITHUB_TOKEN) se passent en variables d'environnement."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from knowledge_collection.models import KNOWLEDGE_TYPES                      # noqa: E402
from knowledge_collection.query_builder import build_queries                  # noqa: E402
from notions import NOTIONS_PATH                                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject"), ap.add_argument("--notion"), ap.add_argument("--limit", type=int)
    ap.add_argument("--types", nargs="+", default=list(KNOWLEDGE_TYPES), choices=KNOWLEDGE_TYPES)
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "mcp_servers.json"))
    ap.add_argument("--delay", type=float, default=1.0, help="pause entre requêtes (politesse, limites des serveurs)")
    ap.add_argument("--admit-unknown-license", action="store_true", help="usage interne : indexer aussi les licences inconnues")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    notions = json.load(open(NOTIONS_PATH, encoding="utf-8"))
    sel = [n for n in notions if (not a.subject or n["subject"] == a.subject)
           and (not a.notion or a.notion.lower() in (n["name"].lower(), n["id"]))][:a.limit]
    if a.dry_run:
        for n in sel:
            for q in build_queries(n, tuple(a.types)):
                print(f"{n['name']:24} {q.content_type:12} {q.source:14} {q.text}")
        return
    from embeddings import get_embedder
    from knowledge_collection.scout_agent import KnowledgeScout, scout_config
    from mcp_client import McpHost, load_config
    host = McpHost(scout_config(load_config(a.config)), connect_timeout=180).start()
    try:
        print("serveurs :", {k: ("OK" if v["connected"] else v["error"][:70]) for k, v in host.status.items()})
        print("capacités indisponibles :", host.unavailable or "aucune")
        scout = KnowledgeScout(host, embedder=get_embedder(None), delay=a.delay, admit_unknown_license=a.admit_unknown_license)
        for rep in scout.run(sel, tuple(a.types)):
            print(rep)
        print("chunks indexables :", sum(1 for _ in open(scout.store.chunks_path, encoding="utf-8")))
    finally:
        host.close()


if __name__ == "__main__":
    main()
