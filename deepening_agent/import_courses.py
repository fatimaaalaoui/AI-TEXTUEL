"""Importe les supports de cours (PDF, TXT, MD, IPYNB, DOCX) -> data/03_chunks/course_chunks.jsonl.

Arborescence attendue : data/01_raw/courses/<id_matière>/<fichiers>
avec <id_matière> parmi : ml, genai, agentic, nlp, genai_text, python.

Usage :  python import_courses.py            (importe tout)
         python import_courses.py --size 180 --overlap 40
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

BASE = Path(__file__).parent
COURSES_DIR = BASE / "data" / "01_raw" / "courses"
OUT = BASE / "data" / "03_chunks" / "course_chunks.jsonl"
SUPPORTED = {".pdf", ".txt", ".md", ".ipynb", ".docx"}


def chunk_text(text: str, size: int = 180, overlap: int = 40) -> list[str]:
    """Découpe en fenêtres de `size` mots avec `overlap` mots de chevauchement."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Il faut size > 0 et 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def extract_pages(path: Path) -> list[tuple[int | None, str]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(PdfReader(str(path)).pages)]
    if ext in (".txt", ".md"):
        return [(None, path.read_text(encoding="utf-8", errors="ignore"))]
    if ext == ".ipynb":
        nb = json.loads(path.read_text(encoding="utf-8"))
        cells = ["".join(c.get("source", [])) for c in nb.get("cells", [])]
        return [(None, "\n\n".join(cells))]
    if ext == ".docx":
        import docx  # python-docx
        return [(None, "\n".join(p.text for p in docx.Document(str(path)).paragraphs))]
    raise ValueError(f"Format non supporté : {ext}")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_courses(courses_dir: Path = COURSES_DIR, out: Path = OUT, size: int = 180, overlap: int = 40) -> int:
    """Import INCRÉMENTAL : seuls les fichiers nouveaux ou modifiés (hash SHA-256) sont retraités ;
    les chunks des fichiers supprimés ou modifiés sont retirés. Renvoie le nombre de chunks ajoutés."""
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_suffix(".state.json")
    config = {"size": size, "overlap": overlap, "version": 2}
    raw = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    # si size/overlap ont changé, tout est réimporté (l'état précédent est ignoré)
    state = raw.get("files", {}) if raw.get("config") == config else {}
    old = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()] if out.exists() else []

    files = {}
    for subj_dir in sorted(p for p in courses_dir.iterdir() if p.is_dir()):
        for path in sorted(subj_dir.rglob("*")):
            if path.suffix.lower() in SUPPORTED:
                files[str(path.relative_to(courses_dir))] = path
    stale = {k for k in state if k not in files} | {k for k, p in files.items() if state.get(k) != _sha(p)}
    kept = [c for c in old if c["path"] not in stale and (state or not old)]
    new_state = {k: v for k, v in state.items() if k not in stale}

    added = []
    for rel in sorted(k for k in files if k in stale or k not in state):
        path = files[rel]
        h = _sha(path)
        for page, text in extract_pages(path):
            for j, chunk in enumerate(chunk_text(text, size, overlap)):
                uid = hashlib.sha1(f"{rel}|{page}|{j}|{chunk}".encode()).hexdigest()[:10]
                added.append({"id": f"{rel.split(os.sep)[0]}-{path.stem}-p{page or 0}-{j}-{uid}",
                              "subject": rel.split(os.sep)[0], "source": path.name, "path": rel,
                              "page": page, "text": chunk})
        new_state[rel] = h
    with out.open("w", encoding="utf-8") as fh:
        for rec in kept + added:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    state_path.write_text(json.dumps({"config": config, "files": new_state}, indent=1), encoding="utf-8")
    return len(added)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=180)
    ap.add_argument("--overlap", type=int, default=40)
    a = ap.parse_args()
    print(f"{import_courses(size=a.size, overlap=a.overlap)} chunks écrits dans {OUT}")
