"""Modèle de données : un document collecté devient un KnowledgeItem (équivalent du TechnologySignal de la veille)."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

SUBJECT_DIRS = {"ml": "machine_learning", "genai": "generative_ai", "agentic": "agentic_ai", "nlp": "nlp",
                "genai_text": "textual_generative_ai", "python": "python"}
# type de connaissance demandé -> dimension d'approfondissement utilisée par le moteur
DIMENSION_OF = {"theoretical": "theoretical", "mathematical": "theoretical", "scientific": "theoretical",
                "technical": "technical", "practical": "practical", "comparative": "comparative", "critical": "critical"}
KNOWLEDGE_TYPES = tuple(DIMENSION_OF)


@dataclass
class Query:
    source: str            # arxiv | github | wikipedia | context7 | documentation | huggingface | web
    text: str
    content_type: str      # un des KNOWLEDGE_TYPES
    notion_id: str


@dataclass
class RawDoc:
    source: str
    title: str
    url: str
    text: str
    source_type: str
    license: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class KnowledgeItem:
    knowledge_id: str
    subject: str
    chapter: str
    concept: str
    notion_id: str
    concept_id: str | None
    source: str
    source_type: str
    title: str
    url: str
    content: str
    language: str
    content_types: list[str]
    dimension: str
    related_concepts: list[str]
    license: str | None
    validation_status: str = "pending"      # pending | admitted | needs_review | rejected
    rejection_reason: str | None = None
    scores: dict = field(default_factory=dict)
    query: str = ""
    collected_at: str = ""
    requested_type: str = ""             # type demandé par la requête (≠ type réel du contenu, détecté par le classifieur)

    def to_dict(self) -> dict:
        return asdict(self)


def make_id(source: str, url: str, title: str) -> str:
    return f"{source}-{hashlib.sha1((url + '|' + title).encode('utf-8')).hexdigest()[:10]}"
