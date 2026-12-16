"""Vérifie les dépendances avant de lancer les tests ou le Scout : python scripts/check_env.py"""
import importlib.util
import sys

CORE = {"fastapi": "fastapi", "httpx": "httpx", "mcp": "mcp[cli]>=1.2,<2", "qdrant_client": "qdrant-client",
        "langgraph": "langgraph", "networkx": "networkx", "sympy": "sympy", "numpy": "numpy", "jsonschema": "jsonschema",
        "pypdf": "pypdf", "pytest": "pytest"}
OPTIONAL = {"sentence_transformers": "sentence-transformers (BGE-M3, cross-encoder : EMBEDDER/RERANKER)"}
missing = [p for m, p in CORE.items() if importlib.util.find_spec(m) is None]
print("Python", sys.version.split()[0])
print("Manquantes :", ", ".join(missing) if missing else "aucune")
for m, p in OPTIONAL.items():
    print("Optionnelle", "OK" if importlib.util.find_spec(m) else "absente", "-", p)
if missing:
    print("\n→ pip install -r requirements.txt")
    sys.exit(1)
