"""Index vectoriel Qdrant (HNSW) avec filtres par métadonnées."""
from __future__ import annotations

import os
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

FILTER_FIELDS = ("subject", "dimension", "source_type", "concept_id")


class QdrantStore:
    def __init__(self, embedder, collection: str = "f1bis", location: str | None = None, client=None):
        """location : ':memory:' (défaut), un chemin de dossier (persistant) ou une URL http(s)://."""
        self.embedder = embedder
        self.collection = collection
        loc = location or os.getenv("QDRANT_URL") or os.getenv("QDRANT_PATH") or ":memory:"
        if client is not None:                      # collection supplémentaire sur le même serveur/stockage
            self.client = client
        elif loc.startswith("http"):
            self.client = QdrantClient(url=loc)
        elif loc == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(path=loc)

    @staticmethod
    def _pid(rid: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, rid))

    def index(self, records: list[dict], batch: int = 64) -> int:
        """records : {rid, text, payload}. Recrée la collection (index complet reproductible)."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(self.collection, vectors_config=VectorParams(
            size=self.embedder.dim, distance=Distance.COSINE))
        for i in range(0, len(records), batch):
            part = records[i:i + batch]
            vecs = self.embedder.embed([r["text"] for r in part])
            self.client.upsert(self.collection, points=[
                PointStruct(id=self._pid(r["rid"]), vector=v.tolist(), payload={**r["payload"], "rid": r["rid"]})
                for r, v in zip(part, vecs)])
        return len(records)

    def search(self, query: str, top_k: int = 10, **filters) -> list[dict]:
        must = [FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items() if v is not None and k in FILTER_FIELDS]
        qv = self.embedder.embed([query])[0].tolist()
        res = self.client.query_points(self.collection, query=qv, limit=top_k,
                                       query_filter=Filter(must=must) if must else None).points
        return [{"rid": p.payload["rid"], "dense_score": float(p.score)} for p in res]

    def count(self) -> int:
        return self.client.count(self.collection).count if self.client.collection_exists(self.collection) else 0
