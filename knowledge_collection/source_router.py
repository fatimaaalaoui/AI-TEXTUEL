"""Quelle source pour quel type de connaissance (tableau de responsabilités des sources)."""
from __future__ import annotations

TYPE_SOURCES = {
    "theoretical": ["wikipedia"],
    "mathematical": ["arxiv", "wikipedia"],
    "scientific": ["arxiv"],
    "technical": ["documentation", "context7", "huggingface"],
    "practical": ["github", "context7"],
    "comparative": ["wikipedia", "web"],
    "critical": ["documentation", "github", "web"],
}
HF_SUBJECTS = {"nlp", "genai", "genai_text", "agentic"}


def sources_for(content_type: str, subject: str, available: set[str] | None = None) -> list[str]:
    srcs = [s for s in TYPE_SOURCES[content_type] if s != "huggingface" or subject in HF_SUBJECTS]
    return [s for s in srcs if available is None or s in available]
