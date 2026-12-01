"""
pipeline/reranker.py
Stage 3 / Phase 4 — Fuse and rerank graph paths + vector chunks + GDS results.

Phase 4 adds:
  - gds_results as a third source type ("graph_gds")
  - GDS paths are scored and reranked alongside document and graph sources
"""

from __future__ import annotations
import os
import re
from typing import List, Dict, Tuple

from domains import get_domain

# "none" turns reranking off (candidates keep their retrieval scores). With
# MODEL_BACKEND=fastembed, Xenova/ms-marco-MiniLM-L-6-v2 (≈90 MB) suits a
# small server; the default bge-reranker-v2-m3 needs ≈2.3 GB.
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3").strip()
RERANKER_OFF   = RERANKER_MODEL.lower() in ("", "none", "off")
_reranker = None


def _get_reranker():
    """A function (query, texts) → relevance scores in 0–1, loaded once."""
    global _reranker
    if _reranker is None:
        from ingestion.embedder import FASTEMBED, FASTEMBED_BATCH, MODEL_BACKEND, model_threads
        print(f"[reranker] Loading model: {RERANKER_MODEL} ({MODEL_BACKEND}) …")
        if MODEL_BACKEND == FASTEMBED:
            import numpy as np
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            model = TextCrossEncoder(RERANKER_MODEL, threads=model_threads(),
                                     enable_cpu_mem_arena=False)

            def score(query: str, texts: List[str]) -> List[float]:
                logits = np.array(list(model.rerank(query, texts, batch_size=FASTEMBED_BATCH)))
                return (1 / (1 + np.exp(-logits))).tolist()     # sigmoid, like below
        else:
            # sentence-transformers' CrossEncoder: FlagEmbedding's FlagReranker
            # breaks with transformers 5 ("no attribute prepare_for_model").
            import torch
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(RERANKER_MODEL)

            def score(query: str, texts: List[str]) -> List[float]:
                return model.predict([(query, t) for t in texts], activation_fn=torch.nn.Sigmoid(),
                                     show_progress_bar=False).tolist()
        _reranker = score
    return _reranker


_TRIPLE = re.compile(r"\s*--\[([A-Z_]+)\]-->\s*")


def _verbalize(path_text: str) -> str:
    """
    "Metformin --[TREATS]--> Type 2 Diabetes [guide.pdf, p.2]" →
    "Metformin treats Type 2 Diabetes [guide.pdf, p.2]".

    The cross-encoder was trained on natural-language passages, so it scores
    a sentence much more sensibly than arrow-and-bracket notation. Only the
    text that is scored changes; the answer LLM still gets the original.
    """
    def verb(m: re.Match) -> str:
        rel = get_domain().relation(m.group(1))
        return f" {rel.verb if rel and rel.verb else m.group(1).lower().replace('_', ' ')} "
    return _TRIPLE.sub(verb, path_text)


def _score_candidates(query: str, candidates: List[str]) -> List[float]:
    """Score each candidate text against the query (0–1) using the cross-encoder."""
    if RERANKER_OFF:
        return [0.5] * len(candidates)
    try:
        return [float(s) for s in _get_reranker()(query, candidates)]
    except Exception as e:
        print(f"[reranker] ⚠️  Reranker unavailable ({e}), using original scores")
        return [0.5] * len(candidates)


def fuse_and_rerank(
    query:          str,
    graph_results:  List[Dict],
    vector_results: List[Dict],
    gds_results:    List[Dict] = [],   # Phase 4: GDS algorithm context
    top_n:          int = 8,
) -> Tuple[List[Dict], str]:
    """
    Merge graph paths, vector chunks, and GDS results; rerank; deduplicate.

    Args:
        query:          Original user query
        graph_results:  Output of graph_retriever.retrieve_graph_context()
        vector_results: Output of vector_retriever.retrieve_vector_context()
        gds_results:    Phase 4 — output of gds_retriever.retrieve_gds_context()
        top_n:          Number of top items to return

    Returns:
        (ranked_items, fused_context_string)
    """
    candidates = []

    # Normalize vector results (type = "document")
    for r in vector_results:
        candidates.append({
            "type":   "document",
            "text":   r["text"],
            "meta":   f"[Doc: {r['source']} p.{r['page']}]",
            "score":  r.get("score", 0.5),
            "source": r.get("source", ""),
            "page":   r.get("page", 0),
        })

    # Normalize graph results (type = "graph")
    for r in graph_results:
        candidates.append({
            "type":       "graph",
            "text":       r["path_text"],
            "meta":       f"[Graph] {r['path_text']}",
            "score":      r.get("confidence", 0.8),
            "confidence": r.get("confidence", 0.8),
            "pages":      r.get("pages", []),
            # Provenance fields from intent-aware retrieval
            "doc_source": r.get("doc_source", ""),
            "doc_page":   r.get("doc_page",   0),
            "excerpt":    r.get("excerpt",    ""),
        })

    # Phase 4: normalize GDS results (type = "graph_gds")
    for r in gds_results:
        candidates.append({
            "type":   "graph_gds",
            "text":   r["path_text"],
            "meta":   f"[GDS] {r['path_text']}",
            "score":  r.get("confidence", 0.75),
        })

    if not candidates:
        return [], ""

    # Deduplicate by text prefix (first 100 chars)
    seen_prefixes = set()
    unique = []
    for c in candidates:
        prefix = c["text"][:100].lower().strip()
        if prefix not in seen_prefixes:
            seen_prefixes.add(prefix)
            unique.append(c)

    # Rerank all unique candidates
    texts         = [_verbalize(c["text"]) if c["type"] == "graph" else c["text"] for c in unique]
    rerank_scores = _score_candidates(query, texts)

    # Combine original score with rerank score (weighted)
    for item, rscore in zip(unique, rerank_scores):
        item["final_score"] = 0.4 * item["score"] + 0.6 * rscore

    # Sort descending and take top-N
    ranked = sorted(unique, key=lambda x: x["final_score"], reverse=True)[:top_n]

    # Build fused context string with source labels
    context_parts = []
    for item in ranked:
        context_parts.append(f"{item['meta']}\n{item['text']}")

    fused_context = "\n\n".join(context_parts)

    source_counts = {
        "document": sum(1 for r in ranked if r["type"] == "document"),
        "graph":    sum(1 for r in ranked if r["type"] == "graph"),
        "gds":      sum(1 for r in ranked if r["type"] == "graph_gds"),
    }
    print(f"[reranker] {len(candidates)} candidates → {len(ranked)} ranked "
          f"(doc={source_counts['document']}, graph={source_counts['graph']}, "
          f"gds={source_counts['gds']})")
    return ranked, fused_context
