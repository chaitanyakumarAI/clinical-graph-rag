"""
vector/qdrant_client.py
Stage 1/3 — Qdrant vector store wrapper.

Collection: one per domain (DomainPack.collection, e.g. device_chunks,
medical_chunks), so domains never share vectors. QDRANT_COLLECTION_<DOMAIN>
(e.g. QDRANT_COLLECTION_MEDICAL) overrides the name for one domain.
Payload stored per point: chunk_id, text, source, page, chunk_index
"""

from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from typing import List, Dict

from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
# Qdrant Cloud needs an API key; a local Qdrant has none
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None


def active_collection() -> str:
    """Qdrant collection of the active domain."""
    from domains import get_domain
    pack = get_domain()
    return os.getenv(f"QDRANT_COLLECTION_{pack.name.upper()}") or pack.collection


def __getattr__(name: str):
    if name == "COLLECTION_NAME":   # old constant, now per domain
        return active_collection()
    raise AttributeError(name)


class VectorStoreUnavailable(RuntimeError):
    """Qdrant could not be reached (not running, wrong QDRANT_URL, network)."""


@contextmanager
def _raise_if_unreachable():
    """Turn Qdrant transport failures into VectorStoreUnavailable (→ HTTP 503)."""
    from qdrant_client.http.exceptions import ResponseHandlingException
    try:
        yield
    except ResponseHandlingException as exc:
        raise VectorStoreUnavailable(
            f"Cannot reach Qdrant at {QDRANT_URL}: {exc}") from exc


class QdrantStore:
    def __init__(self, collection: str | None = None):
        from qdrant_client import QdrantClient

        self.collection = collection or active_collection()
        self.client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30)
        with _raise_if_unreachable():
            self._ensure_collection()

    def _ensure_collection(self):
        from qdrant_client.models import Distance, VectorParams
        from ingestion.embedder import get_embedding_dim

        collections = self.client.get_collections().collections
        existing = [c.name for c in collections]

        if self.collection not in existing:
            dim = get_embedding_dim()

            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=dim,
                    distance=Distance.COSINE,
                ),
            )

            print(f"[qdrant] Created collection '{self.collection}' (dim={dim})")
        else:
            self._check_dimension()

    def _check_dimension(self):
        """
        A collection keeps the vector size it was created with. Searching it
        with another EMBED_MODEL fails deep inside Qdrant, so say what is wrong.
        """
        from ingestion.embedder import MODEL_NAME, get_embedding_dim
        vectors = self.client.get_collection(self.collection).config.params.vectors
        size = getattr(vectors, "size", None)
        if size is not None and size != get_embedding_dim():
            raise RuntimeError(
                f"Qdrant collection '{self.collection}' holds {size}-dim vectors but "
                f"EMBED_MODEL={MODEL_NAME} makes {get_embedding_dim()}-dim ones. Use the "
                f"model it was built with, or another collection "
                f"(QDRANT_COLLECTION_<DOMAIN>) and ingest again.")

    def upsert_chunks(self, chunks: List[Dict], batch_size: int = 100):
        """
        Store chunk embeddings in Qdrant.
        """
        from qdrant_client.models import PointStruct

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            points = []

            for chunk in batch:
                if "embedding" not in chunk:
                    continue

                points.append(
                    PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk["chunk_id"])),
                        vector=chunk["embedding"],
                        payload={
                            "chunk_id": chunk["chunk_id"],
                            "text": chunk["text"],
                            "source": chunk["source"],
                            "page": chunk["page"],
                            "chunk_index": chunk["chunk_index"],
                            "token_count": chunk.get("token_count", 0),
                        },
                    )
                )

            if points:
                with _raise_if_unreachable():
                    self.client.upsert(
                        collection_name=self.collection,
                        points=points,
                    )

        print(f"[qdrant] ✅ Upserted {len(chunks)} chunks into '{self.collection}'")

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Dict]:
        """
        Dense vector search.

        Returns:
            List of dictionaries containing chunk_id, text, source, page and score.
        """

        with _raise_if_unreachable():
            response = self.client.query_points(
                collection_name=self.collection,
                query=query_embedding,
                limit=top_k,
                score_threshold=score_threshold,
            )

        results = response.points

        return [
            {
                "chunk_id": r.payload["chunk_id"],
                "text": r.payload["text"],
                "source": r.payload["source"],
                "page": r.payload["page"],
                "score": r.score,
            }
            for r in results
        ]

    def count(self) -> int:
        return self.client.count(
            collection_name=self.collection
        ).count

    def delete_by_source(self, filename: str) -> int:
        """
        Delete all Qdrant points whose payload.source == filename.

        Used when a document is removed from the registry — this purges its
        embeddings from the vector store.

        Returns:
            Approximate number of points deleted (Qdrant does not return an
            exact count from delete operations; we measure before and after).
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        before = self.count()
        self.client.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="source",
                        match=MatchValue(value=filename),
                    )
                ]
            ),
        )
        after = self.count()
        deleted = max(0, before - after)
        print(f"[qdrant] 🗑️  Deleted ~{deleted} points for source='{filename}'")
        return deleted


if __name__ == "__main__":
    store = QdrantStore()
    print(f"Collection '{store.collection}': {store.count()} points")
