from .arxiv_collector import ArxivCollector
from .context7_collector import Context7Collector
from .documentation_collector import DocumentationCollector
from .github_collector import GithubCollector
from .huggingface_collector import HuggingFaceCollector
from .web_collector import WebCollector
from .wikipedia_collector import WikipediaCollector

ALL = (WikipediaCollector, ArxivCollector, GithubCollector, Context7Collector, DocumentationCollector,
       HuggingFaceCollector, WebCollector)


def build_collectors(host) -> dict:
    return {c.name: c(host) for c in ALL if c(host).available()}
