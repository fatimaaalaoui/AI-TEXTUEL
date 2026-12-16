from ..models import RawDoc
from .base import Collector


class WebCollector(Collector):
    """Blogs/tutoriels via la recherche web (Brave ou DuckDuckGo). Seule la liste de résultats est conservée."""
    name, needs = "web", ("web_search",)

    def collect(self, query, notion):
        r = self.call("web_search", query=query.text)
        if not self.usable(r):
            return []
        return [RawDoc("web", f"Résultats web : {query.text}", "", self.body(r), "web_search_results", None, {})]
