"""Corpus complémentaire : brut (01_raw/complements/<matière>), traité (02_processed), chunks (03_chunks)."""
from __future__ import annotations

import json
from pathlib import Path

from .chunking import chunk_structured
from .classifier import classify
from .models import SUBJECT_DIRS, KnowledgeItem

BASE = Path(__file__).resolve().parent.parent / "data"
CHUNK_WORDS = 220


class KnowledgeStore:
    def __init__(self, base: Path | str = BASE):
        self.base = Path(base)
        self.items_path = self.base / "02_processed" / "knowledge_items.jsonl"
        self.rejected_path = self.base / "02_processed" / "knowledge_rejected.jsonl"
        self.chunks_path = self.base / "03_chunks" / "knowledge_chunks.jsonl"

    def load(self) -> dict[str, KnowledgeItem]:
        if not self.items_path.exists():
            return {}
        out = {}
        for line in self.items_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out[d["knowledge_id"]] = KnowledgeItem(**d)
        return out

    def save_raw(self, item: KnowledgeItem) -> None:
        d = self.base / "01_raw" / "complements" / SUBJECT_DIRS[item.subject]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{item.knowledge_id}.json").write_text(json.dumps(item.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    def save(self, items: dict[str, KnowledgeItem], rejected: list[KnowledgeItem]) -> None:
        self.items_path.parent.mkdir(parents=True, exist_ok=True)
        self.items_path.write_text("".join(json.dumps(i.to_dict(), ensure_ascii=False) + "\n" for i in items.values()),
                                   encoding="utf-8")
        old = self.rejected_path.read_text(encoding="utf-8") if self.rejected_path.exists() else ""
        self.rejected_path.write_text(old + "".join(json.dumps(
            {k: v for k, v in i.to_dict().items() if k != "content"} | {"content_preview": i.content[:200]},
            ensure_ascii=False) + "\n" for i in rejected), encoding="utf-8")

    def build_chunks(self, include_needs_review: bool = False) -> int:
        """Chunks des items admis (et, sur option explicite, « needs_review ») : lus par le moteur au démarrage."""
        ok = {"admitted"} | ({"needs_review"} if include_needs_review else set())
        lines = []
        for it in self.load().values():
            if it.validation_status not in ok or it.source_type in {"curated_summary", "web_search_results"}:
                continue
            for n, text in enumerate(chunk_structured(it.content, CHUNK_WORDS)):
                types, dim = classify(text, it.source_type, it.dimension)       # dimension du CHUNK, d'après son contenu
                lines.append(json.dumps({
                    "id": f"KB:{it.knowledge_id}:{n}", "knowledge_id": it.knowledge_id, "subject": it.subject,
                    "concept_id": it.concept_id, "notion_id": it.notion_id, "concept": it.concept,
                    "dimension": dim, "content_types": types, "title": it.title, "url": it.url,
                    "source": it.source, "source_type": it.source_type, "license": it.license,
                    "validation_status": it.validation_status, "score": it.scores.get("S"), "text": text},
                    ensure_ascii=False))
        self.chunks_path.parent.mkdir(parents=True, exist_ok=True)
        self.chunks_path.write_text("".join(l + "\n" for l in lines), encoding="utf-8")
        return len(lines)
