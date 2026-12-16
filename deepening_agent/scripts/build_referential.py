"""Construit data/knowledge/{subjects,chapters,notions}.json depuis referentiel_source.md et calcule la couverture :
quelles notions ont déjà une fiche (concept du catalogue) et lesquelles restent à rédiger.
La couverture est déterminée par correspondance de nom (alias explicites + titre/mots-clés du concept)."""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import normalize                      # noqa: E402
from seed_concepts import CONCEPTS                # noqa: E402

# notion (normalisée) -> concept du catalogue, quand le nom diffère du titre
ALIASES = {"descente de gradient": "gradient_descent", "gradient descent": "gradient_descent", "pca": "pca",
           "roc auc": "roc_auc", "roc-auc": "roc_auc", "regularisation": "regularization", "tokenisation": "tokenization",
           "filtrage collaboratif": "als", "als": "als", "regression logistique": "logistic_regression",
           "k means": "clustering", "k-means": "clustering", "dbscan": "clustering", "clustering hierarchique": "clustering",
           "gmm": "clustering", "bagging": "random_forest", "random forest": "random_forest", "xgboost": "xgboost",
           "boosting": "xgboost", "lightgbm": "xgboost", "word2vec": "word2vec", "lstm": "lstm", "bert": "bert",
           "self-attention": "self_attention", "attention": "self_attention", "bleu": "bleu_rouge", "rouge": "bleu_rouge",
           "tf-idf": "tfidf", "lora": "lora", "qlora": "lora", "react": "react", "tool calling": "tool_calling",
           "function calling": "tool_calling", "langgraph": "langgraph", "mcp": "mcp", "host": "mcp", "client": "mcp",
           "server": "mcp", "short-term memory": "agent_memory", "long-term memory": "agent_memory",
           "agentic rag": "agentic_rag", "input": "agent_middleware", "output": "agent_middleware",
           "tool middleware": "agent_middleware", "naive rag": "rag", "advanced rag": "rag", "modular rag": "rag",
           "fusion rrf": "rrf", "hnsw": "hnsw", "cag": "cag", "cache-augmented generation": "cag",
           "temperature": "sampling", "top-k": "sampling", "top-p": "sampling", "gan": "gan", "wgan": "wgan",
           "vae": "vae", "autoencoder": "autoencoder", "encoder": "autoencoder", "forward process": "diffusion",
           "reverse process": "diffusion", "ddpm": "diffusion", "fid": "fid", "classes": "oop", "objets": "oop",
           "constructeurs": "oop", "heritage": "oop", "decorateurs": "decorators", "generateurs": "generators",
           "context managers": "context_managers", "async": "asyncio", "await": "asyncio", "asyncio": "asyncio",
           "pytest": "pytest", "transformers": "transformer", "encoder-decoder": "transformer",
           "scaled dot-product attention": "self_attention", "query": "self_attention", "bpe": "tokenization",
           "wordpiece": "tokenization", "sentencepiece": "tokenization", "sgd": "gradient_descent", "adam": "gradient_descent",
           "svm": "svm", "ridge": "regularization", "lasso": "regularization", "elastic net": "regularization"}


def main():
    cur, subjects, chapters, notions = None, [], [], []
    for line in open(os.path.join(ROOT, "data/knowledge/referentiel_source.md"), encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("# "):
            sid, name = [x.strip() for x in line[2:].split("|")]
            cur = sid
            subjects.append({"id": sid, "name": name})
        elif "|" in line and cur:
            ch, items = [x.strip() for x in line.split("|", 1)]
            names = [n.strip() for n in items.split(",") if n.strip()]
            cid = f"{cur}:{re.sub(r'[^a-z0-9]+', '_', normalize(ch)).strip('_')}"
            chapters.append({"id": cid, "subject": cur, "title": ch, "notions": len(names)})
            for n in names:
                key = normalize(n)
                concept = ALIASES.get(key) or ALIASES.get(key.replace(" ", "-"))
                if not concept:
                    for c in CONCEPTS:
                        if c["subject"] == cur and key and key == normalize(c["title"]):
                            concept = c["id"]
                notions.append({"id": f"{cid}:{re.sub(r'[^a-z0-9]+', '_', key).strip('_')}", "subject": cur, "chapter": cid,
                                "chapter_title": ch, "name": n, "concept_id": concept,
                                "status": "fiche_provisoire" if concept else "a_rediger"})
    out = os.path.join(ROOT, "data/knowledge")
    for name, data in (("subjects", subjects), ("chapters", chapters), ("notions", notions)):
        json.dump(data, open(os.path.join(out, f"{name}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(subjects)} matières, {len(chapters)} chapitres, {len(notions)} notions")
    for s in subjects:
        ns = [n for n in notions if n["subject"] == s["id"]]
        cov = sum(1 for n in ns if n["concept_id"])
        print(f"  {s['name']:24} {cov:3}/{len(ns):3} notions rattachées à une fiche ({100 * cov // len(ns)} %)")


if __name__ == "__main__":
    main()
