"""
ingestion/embedder.py
Stage 1/3 — Generate text embeddings for chunks.

Uses BAAI/bge-base-en-v1.5 (768-dim, fast, good medical domain coverage).
Embeddings are stored in Qdrant during Stage 1 ingestion.

MODEL_BACKEND picks how models run:
  sentence-transformers (default)  PyTorch; any Hugging Face model
  fastembed                        ONNX Runtime, no PyTorch; ~5x less memory, for
                                   small servers (Dockerfile.render, 512 MB)
load_text_encoder() is shared with the entity linker, so one model name is
loaded once however many parts of the app use it.
"""

from __future__ import annotations
import os
from typing import Dict, List, Optional
import numpy as np

MODEL_NAME    = os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "sentence-transformers").strip().lower()
FASTEMBED     = "fastembed"
# Largest batch fastembed runs at once: peak memory grows with it
FASTEMBED_BATCH = int(os.getenv("FASTEMBED_BATCH", "2"))

_encoders: Dict[str, object] = {}   # model name → loaded encoder


def model_threads() -> Optional[int]:
    """CPU threads per ONNX model (MODEL_THREADS); None = all cores."""
    value = os.getenv("MODEL_THREADS", "").strip()
    return int(value) if value else None


def fastembed_name(name: str) -> str:
    """fastembed needs the full Hugging Face id ("all-MiniLM-L6-v2" is short for
    "sentence-transformers/all-MiniLM-L6-v2" in sentence-transformers)."""
    return name if "/" in name else f"sentence-transformers/{name}"


class FastEmbedEncoder:
    """
    The part of SentenceTransformer's interface this project uses (encode,
    get_sentence_embedding_dimension), run by fastembed on ONNX Runtime.

    ONNX Runtime's memory arena keeps the peak allocation of every batch, so it
    is turned off: on a 512 MB server that is the difference between fitting
    and not (≈210 MB vs ≈490 MB for bge-small after embedding 32 chunks).
    """

    def __init__(self, name: str):
        from fastembed import TextEmbedding
        self.name   = fastembed_name(name)
        self._model = TextEmbedding(self.name, threads=model_threads(),
                                    enable_cpu_mem_arena=False)
        self._dim: Optional[int] = None

    def encode(self, texts, batch_size: int = 32, show_progress_bar: bool = False,
               normalize_embeddings: bool = True, convert_to_numpy: bool = True):
        single = isinstance(texts, str)
        batch  = [texts] if single else list(texts)
        if not batch:
            return np.zeros((0, self.get_sentence_embedding_dimension()), dtype=np.float32)
        vecs = np.array(list(self._model.embed(batch, batch_size=min(batch_size, FASTEMBED_BATCH))),
                        dtype=np.float32)
        if normalize_embeddings:
            vecs /= np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12, None)
        return vecs[0] if single else vecs

    def get_sentence_embedding_dimension(self) -> int:
        if self._dim is None:
            self._dim = int(self.encode(["dimension"]).shape[1])
        return self._dim


def load_text_encoder(name: str):
    """The encoder for `name` on MODEL_BACKEND, loaded once and then shared."""
    if name not in _encoders:
        print(f"[models] Loading {name} ({MODEL_BACKEND}) …")
        if MODEL_BACKEND == FASTEMBED:
            _encoders[name] = FastEmbedEncoder(name)
        else:
            from sentence_transformers import SentenceTransformer
            _encoders[name] = SentenceTransformer(name)
    return _encoders[name]


def _get_model():
    return load_text_encoder(MODEL_NAME)


def embed_texts(texts: List[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
    """
    Embed a list of texts.

    Args:
        texts:         List of strings to embed
        batch_size:    Batch size for encoding
        show_progress: Show tqdm progress bar

    Returns:
        np.ndarray of shape (len(texts), embedding_dim)
    """
    model = _get_model()
    # BGE models benefit from a query prefix for queries (not documents)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,  # cosine similarity via dot product
        convert_to_numpy=True,
    )
    return embeddings


def embed_chunks(chunks: List[Dict], batch_size: int = 32) -> List[Dict]:
    """
    Add embeddings to chunk dicts in-place.

    Args:
        chunks: Output of chunker.chunk_pages()

    Returns:
        Same chunks with "embedding" key added (list of floats)
    """
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts, batch_size=batch_size)

    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"] = emb.tolist()

    print(f"[embedder] Embedded {len(chunks)} chunks (dim={embeddings.shape[1]})")
    return chunks


def embed_query(query: str) -> List[float]:
    """
    Embed a single query string for retrieval.
    BGE models use a special query prefix for asymmetric retrieval.
    """
    model = _get_model()
    # BGE query prefix improves retrieval quality
    prefixed = f"Represent this sentence for searching relevant passages: {query}"
    emb = model.encode(prefixed, normalize_embeddings=True, convert_to_numpy=True)
    return emb.tolist()


def get_embedding_dim() -> int:
    return _get_model().get_sentence_embedding_dimension()


if __name__ == "__main__":
    sample = ["Metformin treats Type 2 Diabetes.", "Hypertension causes headaches."]
    embs = embed_texts(sample)
    print(f"Shape: {embs.shape}")
    print(f"Sample vector (first 5 dims): {embs[0][:5]}")
