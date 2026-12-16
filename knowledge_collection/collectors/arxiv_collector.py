"""arXiv via le serveur MCP arxiv-mcp-server. Le format réel de sa réponse n'a pas pu être observé (réseau bloqué
dans l'environnement de développement) : l'analyseur accepte du JSON (liste ou dict contenant une liste) et, à défaut,
découpe le texte par identifiants arXiv. À vérifier avec scripts/check_mcp_servers.py."""
from ..models import RawDoc
from ..raw_integrity import is_truncated
from .base import ARXIV_ID, Collector, loads, md_text


class ArxivCollector(Collector):
    name, needs = "arxiv", ("paper_search",)

    def collect(self, query, notion):
        r = self.call("paper_search", query=query.text)
        if not self.usable(r):
            return []
        text = self.body(r)
        data = loads(text)
        papers = []
        if isinstance(data, dict):
            for key in ("papers", "results", "entries", "items", "data"):
                if isinstance(data.get(key), list):
                    papers = data[key]
                    break
        elif isinstance(data, list):
            papers = data
        docs = []
        for p in papers:
            if not isinstance(p, dict):
                continue
            aid = str(p.get("id") or p.get("arxiv_id") or p.get("paper_id") or "")
            m = ARXIV_ID.search(aid or str(p.get("url", "")))
            title = str(p.get("title") or "").strip()
            abstract = md_text(p.get("abstract") or p.get("summary") or "")
            if m and (not abstract or is_truncated(abstract)) and self.host.has("paper_abstract"):
                detail=self.call("paper_abstract",paper_id=m.group(0))
                if self.usable(detail) and not detail.get("suspicious"):
                    body=self.body(detail); parsed=loads(body)
                    if isinstance(parsed,dict):
                        candidate=parsed.get("abstract") or parsed.get("summary")
                        if isinstance(candidate,str) and candidate.strip() and not is_truncated(candidate,detail):
                            abstract=candidate
                    elif parsed is None and body.startswith("Abstract:") and not is_truncated(body,detail):
                        abstract=body.removeprefix("Abstract:").strip()
            if not title or not abstract:
                continue
            url = f"https://arxiv.org/abs/{m.group(1)}" if m else str(p.get("url") or "")
            docs.append(RawDoc("arxiv", title, url, f"{title}. {abstract}", "scientific_paper", None,
                               {"representation": "abstract", "truncated": is_truncated(abstract), "authors": p.get("authors"), "published": p.get("published") or p.get("date")}))
        if not docs and not data:                           # repli : blocs de texte contenant un identifiant arXiv
            for block in [b for b in text.split("\n\n") if b.strip()][:3]:
                m = ARXIV_ID.search(block)
                if m:
                    first = block.strip().splitlines()[0][:150]
                    docs.append(RawDoc("arxiv", first, f"https://arxiv.org/abs/{m.group(1)}", block.strip(),
                                       "scientific_paper", None, {"parsed": "text-fallback", "truncated": is_truncated(block)}))
        return docs[:3]
