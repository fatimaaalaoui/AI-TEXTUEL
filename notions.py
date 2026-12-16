"""Référentiel des notions (356) : chargement léger (sans dépendance lourde), identifiants effectifs, résolution.

Une notion rattachée à une fiche du catalogue utilise l'identifiant de ce concept ; les autres reçoivent un identifiant
« <matière>__<nom> » : le moteur les traite comme des concepts sans fiche, dont le contenu vient du corpus collecté."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

NOTIONS_PATH = Path(__file__).resolve().parent / "data" / "knowledge" / "notions.json"
# noms trop génériques pour être reconnus dans une phrase libre (ils restent sélectionnables via notion_id)
GENERIC = {"input", "output", "server", "host", "client", "query", "key", "value", "classes", "objets", "variables",
           "types", "conditions", "boucles", "encoder", "decoder", "tools", "models", "prompts", "chains", "agents",
           "state", "nodes", "edges", "map", "filter", "reduce", "list", "set", "raise", "try", "except", "finally",
           "async", "await", "evaluation", "architecture", "optimisation", "securite", "monitoring", "similarite",
           "dense", "sparse", "action", "decision", "perception", "raisonnement", "memoire", "outils", "environnement",
           "generateur", "discriminateur", "traduction", "resume", "cosinus", "classes, prompts, conditions",
           "accuracy", "imports", "packages", "fichiers", "txt", "csv", "json", "api", "rest", "args", "kwargs", "lambda"}


def norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", norm(name)).strip("_")


def effective_concept_id(n: dict) -> str:
    return n.get("concept_id") or f"{n['subject']}__{slug(n['name'])}"


def load_notions(path: Path | str = NOTIONS_PATH) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = json.loads(p.read_text(encoding="utf-8"))
    for n in out:
        n["effective_id"] = effective_concept_id(n)
    return out


def is_generic(name: str) -> bool:
    k = norm(name).strip()
    return k in GENERIC or len(k) < 3
