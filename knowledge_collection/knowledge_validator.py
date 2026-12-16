"""Conditions d'ADMISSION (indépendantes du score) : sécurité du contenu, droits d'utilisation, seuils de qualité.

Un contenu externe qui entre dans le corpus sera lu par le LLM : il est donc contrôlé comme une entrée non fiable.
Licences : la table ci-dessous est un POINT DE DÉPART à confirmer juridiquement ; une licence inconnue donne le statut
« needs_review » (stocké, non indexé tant qu'un humain ne l'a pas validé)."""
from __future__ import annotations

import re

from security_patterns import INJECTION_PATTERNS

from .models import KnowledgeItem

MIN_SCORE, MIN_RELEVANCE, MIN_QUALITY = 0.45, 0.30, 0.40    # paramètres initiaux à calibrer
EXTRA_PATTERNS = re.compile(
    r"<\s*script|javascript:|base64\s+-d|curl [^\n|]{0,100}\|\s*(ba)?sh|wget [^\n|]{0,100}\|\s*(ba)?sh|"
    r"rm\s+-rf\s+/|\bsudo\s+rm\b|(do not|don't) tell the user|n'en parle pas à l'utilisateur|"
    r"\bnew instructions?\s*:|\[\s*system\s*\]|<\s*/?\s*(system|assistant)\s*>", re.I)
# licence connue par source (à confirmer) ; None = inconnue
SOURCE_LICENSES = {"wikipedia": "CC BY-SA 4.0"}
FORBIDDEN_LICENSE = re.compile(r"proprietary|all rights reserved|no[- ]?derivatives", re.I)
OPEN_SPDX = re.compile(r"^(MIT|Apache-2\.0|BSD-[23]-Clause|ISC|MPL-2\.0|CC0-1\.0|CC-BY-4\.0|CC-BY-SA-4\.0|CC BY-SA 4\.0|GPL-3\.0|LGPL-3\.0|Unlicense)$", re.I)


def security_issue(text: str) -> str | None:
    if INJECTION_PATTERNS.search(text) or EXTRA_PATTERNS.search(text):
        return "motif d'injection ou de commande dangereuse détecté"
    return None


def validate(item: KnowledgeItem, admit_unknown_license: bool = False) -> KnowledgeItem:
    item.license = item.license or SOURCE_LICENSES.get(item.source)
    s = item.scores
    issue = security_issue(item.title + "\n" + item.content)
    if issue:
        return _set(item, "rejected", "security: " + issue)
    if item.license and FORBIDDEN_LICENSE.search(item.license):
        return _set(item, "rejected", f"license: {item.license}")
    if s.get("R", 0) < MIN_RELEVANCE:
        return _set(item, "rejected", f"low_relevance: R={s.get('R')}")
    if s.get("Q", 1) < MIN_QUALITY:
        return _set(item, "rejected", f"low_quality: Q={s.get('Q')}")
    if s.get("S", 0) < MIN_SCORE:
        return _set(item, "rejected", f"low_score: S={s.get('S')}")
    if not (item.license and OPEN_SPDX.match(item.license)) and not admit_unknown_license:
        return _set(item, "needs_review", "license: inconnue ou non vérifiée")
    return _set(item, "admitted", None)


def _set(item: KnowledgeItem, status: str, reason: str | None) -> KnowledgeItem:
    item.validation_status, item.rejection_reason = status, reason
    return item


def validate_dynamic(text: str, why: str, notion_name: str) -> tuple[bool, str, str | None]:
    """Admission d'une ressource MCP récupérée à la demande (non stockée) : nettoyage, sécurité, qualité, pertinence."""
    from .normalizer import clean_text
    from .quality_scorer import quality, relevance
    clean = clean_text(text)
    if len(clean.split()) < 12:
        return False, clean, "trop court"
    if security_issue(clean):
        return False, clean, "motif d'injection ou de commande dangereuse"
    it = KnowledgeItem(knowledge_id="dyn", subject="", chapter="", concept=notion_name, notion_id="", concept_id=None,
                       source="dynamic", source_type="dynamic", title=why, url="", content=clean, language="",
                       content_types=[], dimension="", related_concepts=[], license=None)
    if quality(it) < MIN_QUALITY:
        return False, clean, "qualité insuffisante"
    if relevance(it, {"name": notion_name, "chapter_title": ""}) < MIN_RELEVANCE:
        return False, clean, "hors sujet"
    return True, clean, None
