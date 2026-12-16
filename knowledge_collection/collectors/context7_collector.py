from mcp_results import LIB_ID_RE
from tool_planner import LIB_NAMES

from ..models import RawDoc
from .base import Collector

NAME_TO_LIB = {"numpy": "numpy", "pandas": "pandas", "fastapi": "fastapi", "pydantic": "pydantic", "pytest": "pytest",
               "spacy": "spacy", "nltk": "nltk", "gensim": "gensim", "qdrant": "qdrant", "pytorch": "pytorch",
               "tensorflow": "tensorflow", "requests": "requests", "langchain": "langchain", "langgraph": "langgraph",
               "llamaindex": "llamaindex", "ollama": "ollama", "xgboost": "xgboost", "lightgbm": "lightgbm",
               "catboost": "catboost", "faiss": "faiss", "chromadb": "chromadb", "milvus": "milvus", "transformers": "transformers"}


class Context7Collector(Collector):
    name, needs = "context7", ("library_resolve", "library_docs")

    @staticmethod
    def library_for(notion: dict) -> str | None:
        key = notion["name"].lower().replace(" ", "")
        return NAME_TO_LIB.get(key) or (LIB_NAMES.get(notion["concept_id"]) if notion.get("concept_id") else None)

    def collect(self, query, notion):
        lib = self.library_for(notion)
        if not lib:
            return []
        r = self.call("library_resolve", name=lib, query=notion["name"])
        m = LIB_ID_RE.search(self.body(r)) if self.usable(r) else None
        if not m:
            return []
        focus = f"{query.text} — {query.content_type}"
        if lib in {"xgboost", "lightgbm", "catboost"}:
            focus += "; Python API and examples"
        d = self.call("library_docs", library_id=m.group(0), query=focus)
        if not self.usable(d):
            return []
        return [RawDoc("context7", f"{lib} — documentation ({notion['name']})", f"https://context7.com{m.group(0)}",
                       self.body(d), "library_docs", None, {"library": lib, "truncated": bool(d.get("truncated") or len(d.get("raw_text", "")) > 12000)})]
