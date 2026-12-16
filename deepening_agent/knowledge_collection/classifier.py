"""Classification du CONTENU réellement récupéré (et non du type demandé dans la requête) par indices textuels.
Le type demandé ne sert que d'arbitre en cas d'égalité. Méthode volontairement simple et inspectable : à remplacer
par un classifieur sémantique (embeddings / LLM) quand un jeu d'étiquettes sera disponible."""
from __future__ import annotations

import re

from .models import DIMENSION_OF

F = re.I | re.M
CUES: dict[str, tuple[list[re.Pattern], int]] = {     # (motifs, nombre d'indices requis)
    "mathematical": ([re.compile(p, F) for p in (
        r"\$[^$\n]{2,}\$", r"\\\[|\\\]|\\begin\{(equation|align)", r"\\(sum|frac|nabla|partial|int|log|exp|mathbb|theta|sigma)\b",
        r"[∑∫∇∂σμθλ≈≤≥∈]", r"\b(theorem|lemma|proof|derivation|derive|dérivation|démonstration|théorème|objective function|"
        r"fonction objectif|loss function|fonction de perte|gradient of|likelihood|vraisemblance)\b")], 2),
    "practical": ([re.compile(p, F) for p in (
        r"^```", r"^\s*(import |from \w+ import |def |class |print\()", r"pip install|npm install|>>> ", r"\b\w+\.fit\(|\.predict\(")], 2),
    "technical": ([re.compile(p, F) for p in (
        r"\b(architecture|algorithm|algorithme|layer|couche|parameters?|paramètres?|pipeline|hyperparam\w*|complexity|"
        r"complexité|data structure|step \d|étape \d|implementation|mécanisme|mechanism|encoder|decoder|index(ation)?)\b",)], 3),
    "comparative": ([re.compile(p, F) for p in (
        r"\b(versus|vs\.?|compared (to|with)|comparé à|contrairement|alors que|whereas|in contrast|à la différence|"
        r"différence entre|difference between|advantages? (over|of)|alternatives?|plutôt que|instead of)\b",)], 2),
    "critical": ([re.compile(p, F) for p in (
        r"\b(limitations?|limites?|drawbacks?|inconvénients?|pitfalls?|pièges?|caveats?|avoid|éviter|best practices?|"
        r"bonnes? pratiques?|common mistakes?|erreurs? fréquentes?|overfit\w*|surapprentissage|warning|attention|"
        r"fails? when|ne fonctionne pas)\b",)], 2),
    "theoretical": ([re.compile(p, F) for p in (
        r"\b(is an? |est une? |defined as|défini comme|définition|refers to|désigne|principle|principe|property|propriété|"
        r"concept|théorie|theory|fondement)\b",)], 2),
    "scientific": ([re.compile(p, F) for p in (
        r"\b(we propose|nous proposons|abstract|et al\.?|arxiv|experiments? (show|demonstrate)|state-of-the-art|"
        r"benchmark|novel (method|approach))\b",)], 2),
}
SOURCE_DEFAULT = {"encyclopedia": "theoretical", "scientific_paper": "scientific", "official_documentation": "technical",
                  "library_docs": "technical", "model_card": "technical", "code_repository": "practical",
                  "web_search_results": "theoretical"}
PRIORITY = ["mathematical", "practical", "comparative", "critical", "technical", "scientific", "theoretical"]


def classify(text: str, source_type: str = "", requested: str | None = None) -> tuple[list[str], str]:
    """Renvoie (types détectés par ordre décroissant, dimension principale parmi les cinq du moteur)."""
    scores = {}
    for t, (pats, need) in CUES.items():
        n = sum(len(p.findall(text)) for p in pats)
        if n >= need:
            scores[t] = n / need
    if source_type == "scientific_paper":
        scores["scientific"] = max(scores.get("scientific", 0), 1.0)
    if not scores:
        d = SOURCE_DEFAULT.get(source_type) or requested or "theoretical"
        return [d], DIMENSION_OF.get(d, "theoretical")
    best = max(scores.values())
    top = [t for t, v in scores.items() if v >= best - 1e-9]
    primary = requested if requested in top else min(top, key=PRIORITY.index)       # la requête n'arbitre que les égalités
    ranked = [primary] + [t for t, _ in sorted(scores.items(), key=lambda kv: -kv[1]) if t != primary]
    return ranked, DIMENSION_OF[primary]
