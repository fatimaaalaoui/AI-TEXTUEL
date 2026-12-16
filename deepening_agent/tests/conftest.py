import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
REQUIRED = {"fastapi": "fastapi", "httpx": "httpx", "mcp": "mcp[cli]>=1.2,<2", "qdrant_client": "qdrant-client",
            "langgraph": "langgraph", "networkx": "networkx", "sympy": "sympy", "numpy": "numpy", "jsonschema": "jsonschema"}


def pytest_configure(config):
    missing = []
    for mod, pkg in REQUIRED.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise pytest.UsageError("Dépendances manquantes : " + ", ".join(missing) +
                                "\n→ pip install -r requirements.txt   (puis relancer pytest)")
