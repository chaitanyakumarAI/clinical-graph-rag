"""
graph/schema_inspector.py
Phase 3 — Live Neo4j schema introspection with TTL cache.

Queries the running graph for the node labels and relationship types that
exist, limited to the active domain (several domains share one database).
Used by cypher_generator.py to build accurate LLM prompts.
"""

from __future__ import annotations
import time
from typing import Dict, Tuple, TYPE_CHECKING

from domains import get_domain

if TYPE_CHECKING:
    from graph.neo4j_client import Neo4jClient

_CACHE_TTL_SECONDS = 300  # 5-minute cache

_cache: Dict[str, Tuple[float, Dict]] = {}   # domain → (timestamp, schema)


def get_live_schema(client: "Neo4jClient", force_refresh: bool = False) -> Dict:
    """
    Return a dict describing the current graph schema:
    {
      "node_labels":      ["Disease", "Drug", ...],
      "relation_types":   ["TREATS", "CAUSES", ...],
      "node_properties":  {"Disease": ["name","confidence","pages",...], ...},
    }

    Results are cached for TTL seconds to avoid hammering Neo4j.
    """
    pack = get_domain()
    cached = _cache.get(pack.name)
    if not force_refresh and cached and (time.time() - cached[0]) < _CACHE_TTL_SECONDS:
        return cached[1]

    schema: Dict = {
        "node_labels":     [],
        "relation_types":  [],
        "node_properties": {},
    }

    # Node labels
    try:
        rows = client.run_query("CALL db.labels() YIELD label RETURN label")
        present = {r["label"] for r in rows}
        schema["node_labels"] = [l for l in pack.entity_names if l in present]
    except Exception:
        # Fallback: the pack's full list
        schema["node_labels"] = list(pack.entity_names)

    # Relationship types
    try:
        rows = client.run_query(
            "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
        )
        present = {r["relationshipType"] for r in rows}
        schema["relation_types"] = [r for r in pack.relation_names if r in present]
    except Exception:
        schema["relation_types"] = list(pack.relation_names)

    # Node properties (sample one node per label to infer properties)
    for label in schema["node_labels"]:
        try:
            rows = client.run_query(
                f"MATCH (n:{label}) RETURN keys(n) AS props LIMIT 1"
            )
            if rows:
                schema["node_properties"][label] = rows[0].get("props", [])
        except Exception:
            schema["node_properties"][label] = ["name", "confidence", "sources", "pages"]

    _cache[pack.name] = (time.time(), schema)
    return schema


def format_schema_for_prompt(schema: Dict) -> str:
    """
    Render the schema as a compact text block for injection into LLM prompts.

    Example output:
        Node Labels: Disease, Drug, Gene, Protein, Pathway, ...
        Relationship Types: TREATS, CAUSES, TARGETS, REGULATES, ...
        Key Properties: name, confidence, sources, pages, extracted_at
    """
    labels = ", ".join(schema.get("node_labels", []))
    rels   = ", ".join(schema.get("relation_types", []))

    # Collect unique property names across all labels
    all_props: set = set()
    for props in schema.get("node_properties", {}).values():
        all_props.update(props)
    # Prioritize key provenance properties in display order
    priority = ["name", "confidence", "sources", "pages", "extracted_at",
                "umls_cui", "mesh_id", "rxnorm_id", "aliases", "stage"]
    sorted_props = [p for p in priority if p in all_props] + \
                   sorted(all_props - set(priority))

    return (
        f"Node Labels: {labels}\n"
        f"Relationship Types: {rels}\n"
        f"Key Node Properties: {', '.join(sorted_props[:12])}\n"
        f"Key Edge Properties: confidence, sources, page_numbers, extracted_at, stage"
    )
