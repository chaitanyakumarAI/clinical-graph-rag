"""
pipeline/query_planner.py
Adaptive query planner — selects retrieval strategy based on question analysis.

Routes (4, not 3):
  vector_only    — factual/definition questions; no entity relationships needed
  hybrid_single  — one relationship hop + document retrieval
  hybrid_multi   — 2+ relationship hops + document retrieval
  gds_augmented  — graph algorithm reasoning (shortest path, similarity, centrality)

The route drives the full retrieval strategy in backend/main.py:
  vector_only   → Qdrant only; skip graph and GDS
  hybrid_single → Qdrant + single-hop Cypher (targeted by intent relation)
  hybrid_multi  → Qdrant + multi-hop Cypher + auto GDS shortest path (if 2 entities)
  gds_augmented → Qdrant + GDS algorithms as primary + Cypher as secondary

Phase 5: context_chunks from Qdrant retrieval enrich the entity identification.

Intent-Aware Enhancement:
  target_relations — Neo4j relation type(s) the question is asking about
  target_labels    — Node label type(s) the question is asking about
  These drive targeted Cypher in graph_retriever instead of blind expansion.
"""

from __future__ import annotations
from typing import List, Literal
from pydantic import BaseModel, field_validator

from llm import RateLimitExhausted, chat_json
from domains import get_domain

_PROMPT_ALIASES = {'SYSTEM_PROMPT': 'planner_system'}


def __getattr__(name: str):
    # Old module-level prompt names, read from the active domain pack
    if name in _PROMPT_ALIASES:
        return getattr(get_domain().prompts, _PROMPT_ALIASES[name])
    raise AttributeError(name)


Route = Literal["vector_only", "hybrid_single", "hybrid_multi", "gds_augmented"]


class QueryPlan(BaseModel):
    route:               Route
    reason:              str
    entities_mentioned:  List[str] = []
    confidence:          float = 0.8
    retrieval_strategy:  str = ""
    # Intent-aware additions — drive targeted graph retrieval
    target_relations:    List[str] = []  # e.g. ["CAUSES", "HAS_SYMPTOM"]
    target_labels:       List[str] = []  # e.g. ["SideEffect", "Symptom"]

    @field_validator("confidence")
    @classmethod
    def clamp(cls, v):
        return max(0.0, min(1.0, float(v)))


# SYSTEM_PROMPT: moved to the domain pack (domains/<name>.py)


def plan_query(
    query:          str,
    provider:       str = "auto",
    context_chunks: List[str] = [],
) -> QueryPlan:
    """
    Adaptively classify a user query into a retrieval route.

    Args:
        query:          The user's medical question
        provider:       "auto" | "gemini" | "groq" | "openai" | "ollama"
        context_chunks: Retrieved chunk snippets for entity grounding (Phase 5)

    Returns:
        QueryPlan with route, reason, entities, confidence, retrieval_strategy,
        target_relations, target_labels
    """
    user_content = f"Question: {query}"
    if context_chunks:
        snippet = "\n\n".join(c[:300] for c in context_chunks[:4])
        user_content += (
            f"\n\nRelevant document excerpts (use to identify entities):\n"
            f"---\n{snippet}\n---"
        )

    try:
        data = chat_json(get_domain().prompts.planner_system, user_content, provider=provider, max_tokens=400)
        # Normalize route names for backward compatibility
        route = data.get("route", "hybrid_single")
        route = _normalize_route(route)
        data["route"] = route
        # Validate relation types against allowed list
        data["target_relations"] = _validate_relations(data.get("target_relations", []))
        data["target_labels"]    = _validate_labels(data.get("target_labels", []))
        return QueryPlan(**data)
    except RateLimitExhausted:
        raise   # no point continuing — the answer step would fail too
    except Exception as e:
        print(f"[query_planner] Planning failed ({e}), defaulting to hybrid_multi")
        return QueryPlan(
            route="hybrid_multi",
            reason="Classification failed — defaulting to hybrid_multi for safety",
            confidence=0.3,
        )


def _validate_relations(relations: list) -> List[str]:
    """Keep only the active domain's relation types (they are put into Cypher text)."""
    allowed = set(get_domain().relation_names)
    valid = [r for r in (relations or []) if isinstance(r, str) and r.upper() in allowed]
    return [r.upper() for r in valid]


def _validate_labels(labels: list) -> List[str]:
    """Keep only the active domain's entity labels."""
    allowed = set(get_domain().entity_names)
    return [l for l in (labels or []) if isinstance(l, str) and l in allowed]


def _normalize_route(route: str) -> str:
    """Map old route names to new adaptive route names."""
    mapping = {
        "no_graph":    "vector_only",
        "single_hop":  "hybrid_single",
        "multi_hop":   "hybrid_multi",
    }
    return mapping.get(route, route)


if __name__ == "__main__":
    from domains import use_domain
    use_domain("medical").__enter__()
    tests = [
        ("What is metformin?",                                          "vector_only"),
        ("What are the common side effects of Metformin?",             "hybrid_single"),
        ("What drugs treat Type 2 Diabetes?",                          "hybrid_single"),
        ("Which diabetes drugs interact with hypertension medications?","hybrid_multi"),
        ("What connects Metformin to AMPK in the graph?",             "gds_augmented"),
        ("What is the shortest path from BRCA1 to chemotherapy?",     "gds_augmented"),
    ]
    print(f"{'Question':<60} {'Expected':<16} {'Got':<16} {'Relations':<20} Conf")
    print("-" * 120)
    for q, expected in tests:
        plan = plan_query(q)
        match = "✅" if plan.route == expected else "❌"
        rels = str(plan.target_relations)
        print(f"{match} {q[:57]:<57} {expected:<16} {plan.route:<16} {rels:<20} {plan.confidence:.2f}")
        print(f"   Labels: {plan.target_labels}  Strategy: {plan.retrieval_strategy}")
