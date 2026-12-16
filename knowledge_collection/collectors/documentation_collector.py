import re
from mcp_results import interpret
from seed_concepts import SOURCES

from ..models import RawDoc
from .base import Collector


class DocumentationCollector(Collector):
    """Documentation officielle : pages `doc` déclarées pour la notion (liste blanche de domaines côté hôte)."""
    name, needs = "documentation", ("doc_fetch",)

    def fetch_pages(self, url):
        r=self.call("doc_fetch",url=url)
        if not self.usable(r): return "", True
        pages=[]; visited=set()
        for _ in range(5):
            body=r.get("raw_text") or r.get("text") or ""
            match=re.search(r"Content truncated.*?start_index of (\d+)",body,re.S)
            pages.append(re.sub(r"<error>Content truncated.*?</error>","",body,flags=re.S))
            if not match: return "\n\n".join(pages), bool(r.get("truncated"))
            offset=int(match.group(1))
            if offset in visited: break
            visited.add(offset)
            spec=self.host.spec("doc_fetch")
            args={k:(v.format(url=url) if isinstance(v,str) else v) for k,v in spec["args"].items()}
            args["start_index"]=offset
            r=interpret("doc_fetch",self.host.call(spec["server"],spec["tool"],args))
            self.responses.append({"capability":"doc_fetch","args":args,"response":r})
            if not self.usable(r): break
        return "\n\n".join(pages), True

    def collect(self, query, notion):
        if getattr(self,"targeted_acquisition",False) and notion.get("name", "").casefold()=="xgboost":
            paths={"technical":["parameter.html","tutorials/model.html"],"critical":["tutorials/param_tuning.html","parameter.html"],"mathematical":["tutorials/model.html"],"practical":["python/python_api.html"]}
            docs=[]
            for path in paths.get(query.content_type,["tutorials/model.html"]):
                url="https://xgboost.readthedocs.io/en/stable/"+path
                text,incomplete=self.fetch_pages(url)
                if text: docs.append(RawDoc("documentation","XGBoost — "+path,url,text,"official_documentation",None,{"truncated":incomplete}))
            return docs
        cid = notion.get("concept_id")
        if not cid:
            return []
        from seed_concepts import CONCEPTS
        c = next((x for x in CONCEPTS if x["id"] == cid), None)
        docs = []
        for sid in (c["sources"] if c else []):
            title, url, typ = SOURCES[sid]
            if typ != "doc":
                continue
            text, incomplete = self.fetch_pages(url)
            if text:
                docs.append(RawDoc("documentation", title, url, text, "official_documentation", None, {"truncated": incomplete}))
        return docs[:2]
