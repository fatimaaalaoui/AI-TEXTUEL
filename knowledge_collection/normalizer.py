"""Normalisation : texte propre, langue, types de contenu, concepts liés, identifiant stable."""
from __future__ import annotations

import re
from datetime import datetime, timezone

from engine import normalize
from github_payload import NOTICE

from notions import effective_concept_id

from .classifier import classify
from .models import KnowledgeItem, Query, RawDoc, make_id

MAX_CONTENT_CHARS = 8000
ZERO_WIDTH = re.compile(r"[​-‏‪-‮⁠﻿]")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
FR_WORDS = {"le", "la", "les", "des", "une", "est", "dans", "pour", "avec", "sur", "qui", "que", "est", "sont", "d'un"}
EN_WORDS = {"the", "of", "and", "is", "in", "to", "for", "with", "that", "this", "are", "on"}


HTML_TAGS = re.compile(r"</?(p|div|span|br|a|img|table|thead|tbody|tr|td|th|ul|ol|li|h[1-6]|em|strong|b|i|u|code|pre|sup|sub|"
                       r"section|article|header|footer|nav|font|center|hr|blockquote|figure|figcaption|details|summary)\b[^>]*>", re.I)
FENCE_SPLIT = re.compile(r"(^```.*?^```[ \t]*$)", re.S | re.M)


def _clean_prose(t: str) -> str:
    t = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", t)
    t = HTML_TAGS.sub(" ", t)                                       # seulement de vraies balises HTML (a < b reste intact)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)                       # images markdown
    t = re.sub(r"^Contents of https?://\S+:\s*", "", t.strip())
    lines = []
    for ln in t.split("\n"):
        lead = re.match(r"[ \t]*", ln).group()                      # l'indentation (code indenté, listes) est conservée
        lines.append(lead + re.sub(r"[ \t]+", " ", ln.strip()))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


def _truncate(t: str, limit: int) -> str:
    if len(t) <= limit:
        return t
    cut = t[:limit]
    if cut.count("```") % 2:                                         # ne jamais couper dans un bloc de code
        cut = cut[:cut.rfind("```")]
    else:
        cut = cut[:max(cut.rfind("\n\n"), limit // 2)]
    return cut.rstrip()


def clean_text(text: str) -> str:
    """Nettoie sans abîmer le code ni les formules : les blocs ``` sont conservés tels quels (indentation comprise),
    le reste perd ses vraies balises HTML, images et espaces superflus."""
    text = ZERO_WIDTH.sub("", CTRL.sub("", text))
    parts = FENCE_SPLIT.split(text)
    out = [p if i % 2 else _clean_prose(p) for i, p in enumerate(parts)]
    return "".join(out).strip()


def detect_language(text: str) -> str:
    words = re.findall(r"[a-zà-ÿ']+", text.lower())[:400]
    fr, en = sum(w in FR_WORDS for w in words), sum(w in EN_WORDS for w in words)
    return "fr" if fr > en else "en"


def related_names(text: str, notion: dict, all_notions: list[dict]) -> list[str]:
    """Notions du même chapitre ou de la même matière citées dans le texte."""
    nt = normalize(text)
    own = normalize(notion["name"])
    out = []
    for n in all_notions:
        key = normalize(n["name"])
        if n["id"] != notion["id"] and key != own and len(key) > 3 and n["subject"] == notion["subject"] \
                and re.search(r"\b" + re.escape(key) + r"\b", nt):
            out.append(n["name"])
    return out[:8]


def to_item(doc: RawDoc, query: Query, notion: dict, all_notions: list[dict]) -> KnowledgeItem | None:
    text = clean_text(doc.text)
    if NOTICE.match(text):
        return None
    if len(text.split()) < 8:
        return None
    types, dimension = classify(text, doc.source_type, query.content_type)
    return KnowledgeItem(
        knowledge_id=make_id(doc.source, doc.url, doc.title), subject=notion["subject"],
        chapter=notion["chapter_title"], concept=notion["name"], notion_id=notion["id"],
        concept_id=effective_concept_id(notion), source=doc.source, source_type=doc.source_type,
        title=clean_text(doc.title)[:200], url=doc.url, content=text, language=detect_language(text),
        content_types=types, dimension=dimension, requested_type=query.content_type, related_concepts=related_names(text, notion, all_notions),
        license=doc.license, query=query.text, collected_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
