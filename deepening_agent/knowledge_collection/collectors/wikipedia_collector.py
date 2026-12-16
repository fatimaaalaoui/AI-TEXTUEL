from urllib.parse import quote

from mcp_results import wiki_titles

from ..models import RawDoc
from ..raw_integrity import unwrap_summary
from .base import Collector


class WikipediaCollector(Collector):
    name, needs = "wikipedia", ("wiki_search", "wiki_summary")

    def collect(self, query, notion):
        r = self.call("wiki_search", query=query.text)
        titles = wiki_titles(r, 1) if self.usable(r) else []
        if not titles:
            return []
        s = self.call("wiki_summary", title=titles[0])
        if not self.usable(s):
            return []
        url = "https://fr.wikipedia.org/wiki/" + quote(titles[0].replace(" ", "_"))
        return [RawDoc("wikipedia", titles[0], url, unwrap_summary(s.get("text") or self.body(s)), "encyclopedia", None, {"search": query.text})]
