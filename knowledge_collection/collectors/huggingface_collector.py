from ..models import RawDoc
from .base import Collector

# model cards de référence (page publique huggingface.co, lue via le serveur fetch et sa liste blanche)
MODEL_CARDS = {"bert": "google-bert/bert-base-uncased", "roberta": "FacebookAI/roberta-base",
               "camembert": "almanach/camembert-base", "bge-m3": "BAAI/bge-m3", "minilm": "sentence-transformers/all-MiniLM-L6-v2",
               "sbert": "sentence-transformers/all-MiniLM-L6-v2", "e5": "intfloat/multilingual-e5-base",
               "bge": "BAAI/bge-m3", "qwen": "Qwen/Qwen2.5-7B-Instruct", "llama": "meta-llama/Llama-3.1-8B",
               "mistral": "mistralai/Mistral-7B-v0.1", "stable diffusion": "stable-diffusion-v1-5/stable-diffusion-v1-5"}


class HuggingFaceCollector(Collector):
    name, needs = "huggingface", ("doc_fetch",)

    def collect(self, query, notion):
        repo = MODEL_CARDS.get(notion["name"].lower())
        if not repo:
            return []
        url = f"https://huggingface.co/{repo}"
        r = self.call("doc_fetch", url=url)
        return [RawDoc("huggingface", f"Model card : {repo}", url, self.body(r), "model_card", None, {"repo": repo})] \
            if self.usable(r) else []
