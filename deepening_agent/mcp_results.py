"""Interprétation des réponses des serveurs MCP externes.

Plusieurs serveurs répondent « succès » (ok=True) alors qu'ils n'ont rien trouvé (réseau coupé, aucun résultat) :
Wikipédia renvoie `results: []` ou `summary: null`, DuckDuckGo un message « No results ». Ces réponses ne doivent
JAMAIS devenir du contenu pour l'étudiant : `interpret` les marque `empty` et `follow_up` n'enchaîne que sur du
contenu réel. Tout texte reste une donnée non fiable.
"""
from __future__ import annotations

import json
from github_payload import payload, file_text
import re

LIB_ID_RE = re.compile(r"(?<![\w/])/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?")


def _struct(r: dict) -> dict | None:
    for value in (r.get("structured"), r.get("raw_text"), r.get("text")):
        for _ in range(8):
            if isinstance(value, str):
                try: value = json.loads(value)
                except (ValueError, TypeError): break
            elif isinstance(value, dict):
                if set(value) == {"result"}: value=value["result"]
                else: return value
            else: break
    return None


def wiki_titles(r: dict, limit: int = 3) -> list[str]:
    if "titles" in r:
        return r["titles"][:limit]
    s = _struct(r) or {}
    out = []
    for it in s.get("results") or []:
        t = it.get("title") if isinstance(it, dict) else None
        if t:
            out.append(str(t))
    return out[:limit]


def interpret(capability: str, r: dict) -> dict:
    """Ajoute `empty` (+ `empty_reason`) et reformule le texte quand le format est connu."""
    r["empty"] = False
    if not r.get("ok"):
        return r
    text = (r.get("raw_text") or r.get("text") or "").strip()
    data = _struct(r) or {}
    status = str(data.get("status", "")).lower()
    if status in {"rate_limited", "error", "failed", "no_results"} or data.get("http_status") == 429 or data.get("error"):
        r.update(empty=True, empty_reason=status or "upstream_error", retry_after_seconds=data.get("retry_after_seconds"))
        return r
    if "Content truncated" in text:
        r["truncated"] = True
    if capability == "wiki_search":
        titles = wiki_titles(r, 5)
        if not titles:
            r.update(empty=True, empty_reason="Wikipédia : aucun article trouvé")
        else:
            r["titles"] = titles
            r["text"] = "Articles : " + " ; ".join(titles)
    elif capability == "wiki_summary":
        s = _struct(r) or {}
        if not s.get("summary") or s.get("error"):
            r.update(empty=True, empty_reason="Wikipédia : résumé indisponible")
        else:
            r["text"] = f"{s.get('title', '')} — {s['summary']}"
    elif capability == "web_search":
        value = payload(r)
        if isinstance(value, dict):
            value = value.get("web", value)
            if isinstance(value, dict):
                value = value.get("results", value.get("items", value))
        if not value or (isinstance(value, str) and re.match(
                r"(?i)^\s*(?:no (?:search )?results?\b|aucun résultat|0 results?\b|null$)", value)):
            r.update(empty=True, empty_reason="recherche web : aucun résultat")
        elif not text:
            r["text"] = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    elif capability == "github_get_file":
        listing = payload(r)
        if isinstance(listing, dict):
            listing = listing.get("entries", listing.get("items"))
        if not isinstance(listing, list) and not file_text(r):
            r.update(empty=True, empty_reason="GitHub : contenu du fichier absent ou illisible")
    elif capability == "github_search_repos" and payload(r):
        pass
    elif capability == "library_resolve":
        if not LIB_ID_RE.search(text):
            r.update(empty=True, empty_reason="documentation de bibliothèque : bibliothèque non trouvée")
    elif not text:
        r.update(empty=True, empty_reason="réponse vide")
    return r


def follow_up(call: dict, r: dict, host) -> dict | None:
    """Étape suivante d'un enchaînement (recherche -> résumé ; résolution d'ID -> documentation)."""
    nxt = call.get("then")
    if not nxt or not r.get("ok") or r.get("empty") or not host.has(nxt["capability"]):
        return None
    spec = host.spec(nxt["capability"])
    if nxt["capability"] == "wiki_summary":
        titles = wiki_titles(r, 1)
        if not titles:
            return None
        args = {k: (v.format(title=titles[0]) if isinstance(v, str) else v) for k, v in spec["args"].items()}
        return {"capability": "wiki_summary", "server": spec["server"], "tool": spec["tool"], "args": args,
                "why": f"résumé Wikipédia : {titles[0]}"}
    if nxt["capability"] == "library_docs":
        m = LIB_ID_RE.search(r.get("raw_text") or r.get("text") or "")
        if not m:
            return None
        args = {k: (v.format(library_id=m.group(0), query=nxt["query"]) if isinstance(v, str) else v)
                for k, v in spec["args"].items()}
        return {"capability": "library_docs", "server": spec["server"], "tool": spec["tool"], "args": args,
                "why": f"documentation de bibliothèque {m.group(0)}"}
    return None
