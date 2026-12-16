"""Génère data/02_processed/catalog.json (105 fiches) et data/01_raw/sources_manifest.csv."""
import csv
import json
from pathlib import Path

from seed_concepts import CONCEPTS, DIM_LABEL, SOURCES, SUBJECTS

BASE = Path(__file__).parent
DIMENSIONS = ["theoretical", "technical", "practical", "comparative", "critical"]


def build_catalog() -> dict:
    subj_name = {s["id"]: s["name"] for s in SUBJECTS}
    concepts, fiches = [], []
    for c in CONCEPTS:
        concepts.append({k: c[k] for k in
                         ("id", "subject", "chapter", "title", "keywords", "prerequisites", "related", "sources")}
                        | {"subject_name": subj_name[c["subject"]]})
        for dim in DIMENSIONS:
            if not c.get(dim):
                continue
            fiches.append({
                "id": f"{c['id']}:{dim}",
                "concept_id": c["id"],
                "subject": c["subject"],
                "subject_name": subj_name[c["subject"]],
                "chapter": c["chapter"],
                "title": f"{c['title']} - {DIM_LABEL[dim]}",
                "dimension": dim,
                "text": c[dim],
                "keywords": c["keywords"],
                "source_ids": c["sources"],
                "status": "draft_original",
            })
    return {"subjects": SUBJECTS, "concepts": concepts, "fiches": fiches}


def write_manifest(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source_id", "title", "url", "type", "status"])
        for sid, (title, url, typ) in SOURCES.items():
            w.writerow([sid, title, url, typ, "a_verifier"])


def main() -> None:
    cat = build_catalog()
    out = BASE / "data" / "02_processed" / "catalog.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cat, ensure_ascii=False, indent=2), encoding="utf-8")
    write_manifest(BASE / "data" / "01_raw" / "sources_manifest.csv")
    print(f"{len(cat['subjects'])} matières, {len(cat['concepts'])} concepts, {len(cat['fiches'])} fiches -> {out}")


if __name__ == "__main__":
    main()
