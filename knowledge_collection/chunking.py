"""Chunking structurel : titres, blocs de code et formules sont des unités ; on ne coupe jamais au milieu d'un bloc de code.
Chaque chunk reprend son chemin de titres (Structure-Based) ; les paragraphes trop longs sont découpés par phrases (Recursive)."""
from __future__ import annotations

import re

FENCE = re.compile(r"^```")
HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý0-9\\$])")
MAX_CODE_WORDS = 500


def _blocks(text: str) -> list[tuple[str, str]]:
    """[(kind, texte)] avec kind ∈ heading | code | para ; les blocs de code et les formules display restent entiers."""
    out, lines, i = [], text.split("\n"), 0
    buf: list[str] = []

    def flush():
        if buf and "".join(buf).strip():
            out.append(("para", "\n".join(buf).rstrip()))
        buf.clear()

    while i < len(lines):
        ln = lines[i]
        if FENCE.match(ln.strip()):
            flush()
            j = i + 1
            while j < len(lines) and not FENCE.match(lines[j].strip()):
                j += 1
            out.append(("code", "\n".join(lines[i:j + 1])))
            i = j + 1
            continue
        if ln.strip().startswith(("$$", "\\[")) and not ln.strip().endswith(("$$", "\\]")) or ln.strip() in ("$$", "\\["):
            flush()
            closer = "$$" if ln.strip().startswith("$$") else "\\]"
            j = i + 1
            while j < len(lines) and closer not in lines[j]:
                j += 1
            out.append(("para", "\n".join(lines[i:j + 1])))
            i = j + 1
            continue
        m = HEADING.match(ln)
        if m:
            flush()
            out.append(("heading", ln))
        elif not ln.strip():
            flush()
        else:
            buf.append(ln)
        i += 1
    flush()
    return out


def _split_prose(text: str, max_words: int) -> list[str]:
    if len(text.split()) <= max_words:
        return [text]
    parts, cur, n = [], [], 0
    for sent in SENT.split(text):
        w = len(sent.split())
        if cur and n + w > max_words:
            parts.append(" ".join(cur)); cur, n = cur[-1:], len(cur[-1].split())      # 1 phrase de recouvrement
        cur.append(sent); n += w
    if cur:
        parts.append(" ".join(cur))
    return parts


def _split_code(block: str, max_words: int) -> list[str]:
    if len(block.split()) <= max_words:
        return [block]
    lines = block.split("\n")
    fence_open, body = lines[0], lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]
    parts, cur, n = [], [], 0
    for ln in body:
        w = len(ln.split())
        if cur and n + w > max_words:
            parts.append("\n".join([fence_open, *cur, "```"])); cur, n = [], 0
        cur.append(ln); n += w
    if cur:
        parts.append("\n".join([fence_open, *cur, "```"]))
    return parts


def chunk_structured(text: str, max_words: int = 220, min_words: int = 25) -> list[str]:
    path: list[str] = []
    chunks: list[str] = []
    cur: list[str] = []
    n = 0

    def prefix() -> str:
        return (" > ".join(path) + "\n") if path else ""

    def emit():
        nonlocal cur, n
        body = "\n\n".join(cur).strip()
        if body and (len(body.split()) >= min_words or not chunks):
            chunks.append(prefix() + body)
        elif body:                                   # trop court : rattaché au chunk précédent
            chunks[-1] = chunks[-1] + "\n\n" + body
        cur, n = [], 0

    for kind, blk in _blocks(text):
        if kind == "heading":
            emit()
            level = len(blk) - len(blk.lstrip("#"))
            path[:] = path[:level - 1] + [blk.lstrip("#").strip()]
            continue
        pieces = _split_code(blk, MAX_CODE_WORDS) if kind == "code" else _split_prose(blk, max_words)
        for piece in pieces:
            w = len(piece.split())
            if cur and n + w > max_words:
                emit()
            cur.append(piece); n += w
            if kind == "code" and w > max_words:      # un gros bloc de code reste un chunk à lui seul
                emit()
    emit()
    return chunks
