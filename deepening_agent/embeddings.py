"""Embeddings : BGE-M3 en production, hachage de n-grammes en secours hors ligne (tests / CI).

EMBEDDER=bge-m3  -> sentence-transformers, modèle BAAI/bge-m3 (téléchargement Hugging Face requis)
EMBEDDER=hashing -> défaut, déterministe, sans téléchargement. NE REMPLACE PAS un vrai modèle sémantique :
                    il capte les variantes orthographiques et sous-mots, pas la synonymie.
"""
from __future__ import annotations

import os
import zlib

import numpy as np

from engine import normalize, tokenize


class HashingEmbedder:
    name = "hashing-ngrams"
    min_score = 0.30          # seuil de pertinence cosinus propre à cet embedder

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            v[zlib.crc32(("w:" + tok).encode()) % self.dim] += 2.0
            padded = f"<{tok}>"
            for n in (3, 4):
                for i in range(len(padded) - n + 1):
                    v[zlib.crc32(("c:" + padded[i:i + n]).encode()) % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class SentenceTransformerEmbedder:
    min_score = 0.45

    def __init__(self, model: str = "BAAI/bge-m3"):
        from sentence_transformers import SentenceTransformer  # import paresseux (lourd)
        self.name = model
        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(name: str | None = None):
    name = (name or os.getenv("EMBEDDER", "hashing")).lower()
    if name in ("bge-m3", "bge_m3", "bge"):
        return SentenceTransformerEmbedder("BAAI/bge-m3")
    if name == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Embedder inconnu : {name!r} (hashing | bge-m3)")
