"""Vérifie sur TA machine les serveurs MCP réels (arXiv, fetch) : connexion, outils, capacités, un appel réel.
Prérequis : uv installé (pip install uv) et accès Internet.   Usage : python scripts/check_mcp_servers.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mcp_client import McpHost, load_config  # noqa: E402

cfg = load_config(str(ROOT / "configs" / "mcp_servers.json"))
cfg["servers"].pop("f1bis", None)                      # on teste uniquement les serveurs externes
host = McpHost(cfg, connect_timeout=240).start()
print("Connexions :", json.dumps(host.status, indent=1, ensure_ascii=False))
print("Capacités indisponibles :", host.unavailable or "aucune")
print("\n--- arXiv : search_papers ---")
print(host.call("arxiv", "search_papers", {"query": "XGBoost", "max_results": 2}))
print("\n--- fetch : documentation XGBoost ---")
r = host.call("fetch", "fetch", {"url": "https://xgboost.readthedocs.io/", "max_length": 1000})
print({k: v for k, v in r.items() if k != "structured"})
print("\n--- Audit ---")
print(json.dumps(host.audit.records, indent=1))
host.close()
