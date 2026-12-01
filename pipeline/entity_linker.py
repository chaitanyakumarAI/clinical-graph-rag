"""
pipeline/entity_linker.py
Link query-time entity names to Neo4j node IDs using a 3-tier cascade.

Tier 1 — Exact / alias match    (score 1.0)  — fast dict lookup
Tier 2 — Fuzzy match            (score ≥ 0.82) — rapidfuzz partial_ratio;
                                                  whole words only for short names
Tier 3 — Embedding similarity   (score ≥ 0.78) — sentence-transformers cosine

Tier 3 activates only when tiers 1+2 both fail, so the common case (exact/fuzzy)
remains fast. The name index and embedding index are built once per domain from
that domain's graph nodes, and cached until invalidate_cache() (after an ingest
or delete).

Handles paraphrases that fuzzy matching misses, e.g.
  medical: "blood thinner"     → Warfarin
  devices: "won't empty water" → Water does not drain
"""

from __future__ import annotations
import os
from typing import List, Dict, Optional, Tuple

import numpy as np
from rapidfuzz import fuzz, process as rfprocess

from domains import get_domain
from graph.neo4j_client import Neo4jClient

FUZZY_THRESHOLD    = 82    # rapidfuzz partial_ratio threshold (0-100)
SHORT_NAME_LEN     = 4     # names this short must match whole words (see _fuzzy_score)
# Model for tier 3: LINKER_MODEL, else EMBED_MODEL (one model for chunks and
# names, which saves memory), else all-MiniLM-L6-v2. The threshold depends on
# the model: bge models score unrelated names higher than MiniLM does, so
# bge-small-en-v1.5 needs about 0.80 for the precision MiniLM has at 0.78.
EMBED_MODEL        = os.getenv("LINKER_MODEL") or os.getenv("EMBED_MODEL") or "all-MiniLM-L6-v2"
EMBED_THRESHOLD    = float(os.getenv("LINKER_THRESHOLD", "0.78"))


def _fuzzy_score(query: str, candidate: str, **kwargs) -> float:
    """
    partial_ratio scores 100 whenever the shorter string appears anywhere in
    the longer one, which is right for "metformin hydrochloride" → "Metformin"
    but links "ram" to "Quick 30 Program" and "led" to "Disabled". When either
    side is a short name (abbreviation, error code), only whole words count.
    """
    if min(len(query), len(candidate)) <= SHORT_NAME_LEN:
        return fuzz.token_set_ratio(query, candidate, **kwargs)
    return fuzz.partial_ratio(query, candidate, **kwargs)


# ── Embedding linker (tier 3) ─────────────────────────────────────────────────

class _EmbeddingLinker:
    """
    Cosine-similarity entity linker (sentence-transformers or fastembed,
    see MODEL_BACKEND). Node name embeddings are computed once and cached.
    """

    def __init__(self, model_name: str = EMBED_MODEL):
        self._model_name = model_name
        self._model      = None
        self._names:  List[str]        = []
        self._matrix: Optional[np.ndarray] = None   # shape (N, D), L2-normalised

    def _load_model(self):
        if self._model is None:
            # Shared by every domain's index and with the chunk embedder
            from ingestion.embedder import load_text_encoder
            try:
                self._model = load_text_encoder(self._model_name)
            except ImportError as e:
                raise ImportError(
                    f"Embedding model library not installed ({e}); "
                    "pip install sentence-transformers, or fastembed with MODEL_BACKEND=fastembed"
                ) from e

    def build_index(self, names: List[str]):
        """Encode all graph node names and build the cosine-similarity index."""
        if not names:
            return
        self._load_model()
        vecs = self._model.encode(names, show_progress_bar=False, batch_size=512,
                                   normalize_embeddings=True)
        self._names  = names
        self._matrix = np.array(vecs, dtype=np.float32)

    def query(self, term: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Return top_k (name, cosine_similarity) pairs for a query term."""
        if self._matrix is None or not self._names:
            return []
        self._load_model()
        vec = self._model.encode([term], show_progress_bar=False,
                                  normalize_embeddings=True)[0].astype(np.float32)
        scores = self._matrix @ vec   # cosine similarity (matrix already normalised)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self._names[i], float(scores[i])) for i in top_idx]

    @property
    def ready(self) -> bool:
        return self._matrix is not None


# ── Module-level caches (one per domain) ──────────────────────────────────────

class _DomainIndex:
    def __init__(self):
        self.nodes:  Optional[Dict]  = None    # {lower_name → {name, label, aliases}}
        self.embed:  _EmbeddingLinker = _EmbeddingLinker()
        self.built:  bool            = False


_indexes: Dict[str, _DomainIndex] = {}


def _index() -> _DomainIndex:
    return _indexes.setdefault(get_domain().name, _DomainIndex())


def _get_all_node_names(client: Neo4jClient) -> Dict[str, Dict]:
    """Build {lower_name → node_info} from the active domain's named nodes."""
    cypher = """
    MATCH (n)
    WHERE n.name IS NOT NULL
      AND any(l IN labels(n) WHERE l IN $labels)
    RETURN n.name    AS name,
           labels(n)[0] AS label,
           n.aliases AS aliases
    """
    rows  = client.run_query(cypher, {"labels": list(get_domain().entity_names)})
    index = {}
    for row in rows:
        name    = row["name"]
        aliases = row.get("aliases") or []
        entry   = {"name": name, "label": row["label"], "aliases": aliases}
        index[name.lower()] = entry
        for alias in aliases:
            if alias:
                index[alias.lower()] = entry
    return index


def _ensure_embed_index(idx: _DomainIndex):
    """Build the embedding index the first time it is needed."""
    if idx.built:
        return
    # Use canonical names (de-duplicated from index values)
    canonical = list({v["name"]: v for v in idx.nodes.values()}.keys())
    try:
        idx.embed.build_index(canonical)
        idx.built = True
        print(f"[entity_linker] Embedding index built: {len(canonical)} nodes")
    except ImportError as e:
        print(f"[entity_linker] Embedding tier disabled ({e})")


# ── Public API ────────────────────────────────────────────────────────────────

def link_entities(
    entity_names:  List[str],
    client:        Neo4jClient,
    refresh_cache: bool = False,
) -> List[Dict]:
    """
    Resolve query entity names to Neo4j nodes via 3-tier cascade.

    Returns:
        List of resolved dicts:
        {query_term, neo4j_name, label, score, method}
        Unresolved entities are omitted with a warning.
    """
    idx = _index()
    if idx.nodes is None or refresh_cache:
        idx.nodes = _get_all_node_names(client)
        idx.built = False   # force rebuild when cache refreshes
    _node_cache = idx.nodes

    linked: List[Dict] = []

    for term in entity_names:
        lower = term.lower().strip()
        if not lower:
            continue

        # ── Tier 1: Exact / alias match ──────────────────────────────────────
        if lower in _node_cache:
            e = _node_cache[lower]
            linked.append({
                "query_term": term, "neo4j_name": e["name"],
                "label": e["label"], "score": 1.0, "method": "exact",
            })
            continue

        # ── Tier 2: Fuzzy match ───────────────────────────────────────────────
        candidates = list(_node_cache.keys())
        result = rfprocess.extractOne(lower, candidates, scorer=_fuzzy_score)
        if result and result[1] >= FUZZY_THRESHOLD:
            e = _node_cache[result[0]]
            linked.append({
                "query_term": term, "neo4j_name": e["name"],
                "label": e["label"], "score": result[1] / 100.0, "method": "fuzzy",
            })
            continue

        # ── Tier 3: Embedding similarity ─────────────────────────────────────
        try:
            _ensure_embed_index(idx)
            if idx.embed.ready:
                top = idx.embed.query(term, top_k=3)
                for cand_name, sim in top:
                    if sim >= EMBED_THRESHOLD:
                        # Map back to canonical entry via the name cache
                        e = _node_cache.get(cand_name.lower())
                        if e:
                            linked.append({
                                "query_term": term, "neo4j_name": e["name"],
                                "label": e["label"],
                                "score": round(sim, 4), "method": "embedding",
                            })
                            break
                else:
                    # No tier matched
                    print(f"[entity_linker] ⚠️  Unresolved after 3 tiers: '{term}'")
                    continue
            else:
                print(f"[entity_linker] ⚠️  Embedding not ready, skipping: '{term}'")
        except Exception as e_err:
            print(f"[entity_linker] Embedding tier error for '{term}': {e_err}")

    n_resolved = len(linked)
    n_total    = len([t for t in entity_names if t.strip()])
    methods    = {}
    for r in linked:
        methods[r["method"]] = methods.get(r["method"], 0) + 1
    method_str = ", ".join(f"{m}={c}" for m, c in methods.items())
    print(f"[entity_linker] {n_resolved}/{n_total} linked "
          f"({method_str or 'none'})")
    return linked


def invalidate_cache():
    """Force rebuild of every domain's name cache and embedding index on next call."""
    _indexes.clear()
