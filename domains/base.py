"""
domains/base.py
The contract every domain pack fills in.

A domain pack is everything that is specific to one subject area: which entity
and relation types exist, which relations may join which types (the ontology),
the wording of every LLM prompt, abbreviations, example questions and how the
UI draws each type. The pipeline code reads all of this from the active pack,
so the same retrieval, graph and UI code serves every domain.

Packs must use disjoint entity labels. All domains share one Neo4j database,
and the label set is what keeps their graphs apart (see docs/ADDING_A_DOMAIN.md).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Tuple


@dataclass(frozen=True)
class EntityType:
    name:        str
    group:       str            # heading in the extraction prompt / legend
    description: str
    slot:        int = 0        # UI colour slot 1-8 (0 = neutral "other" colour)
    shape:       str = "ellipse"  # Cytoscape node shape (second visual channel)


@dataclass(frozen=True)
class RelationType:
    name:        str
    description: str
    domain:      FrozenSet[str] = frozenset()   # allowed subject types; empty = any
    range:       FrozenSet[str] = frozenset()   # allowed object types;  empty = any
    verb:        str = ""       # plain-English verb for reranking ("treats")


@dataclass(frozen=True)
class Prompts:
    extraction_system:   str
    extraction_user:     str    # .format(text=...)
    spotter_system:      str
    planner_system:      str
    rewriter_system:     str
    cypher_system:       str    # .format(schema_text=, confidence_min=, max_hops=)
    cypher_user:         str    # .format(question=, entities_text=, route=)
    generator_system:    str
    completeness_system: str


@dataclass(frozen=True)
class Example:
    """An example question for the UI's empty state."""
    text: str
    kind: str       # short label shown above the question
    icon: str       # icon name from frontend/src/Icon.jsx


@dataclass(frozen=True)
class DomainPack:
    name:           str                     # value of DOMAIN / X-Domain
    title:          str                     # app name shown in the UI
    tagline:        str                     # one line under the title
    subject:        str                     # "medical", "device troubleshooting"
    entity_types:   Tuple[EntityType, ...]
    relation_types: Tuple[RelationType, ...]
    prompts:        Prompts
    collection:     str                     # Qdrant collection for this domain's chunks
    abbreviations:  Dict[str, str] = field(default_factory=dict)
    examples:       Tuple[Example, ...] = ()
    # Optional extra identifier properties and the labels they are indexed on,
    # e.g. {"umls_cui": ["Drug", "Disease"]}. Empty for most domains.
    id_indexes:     Dict[str, List[str]] = field(default_factory=dict)
    # Optional features: "id_linking" (ingestion/identifier_linker.py)
    features:       FrozenSet[str] = frozenset()

    # ── Derived views (used throughout the pipeline) ──────────────────────────

    @property
    def entity_names(self) -> List[str]:
        return [t.name for t in self.entity_types]

    @property
    def relation_names(self) -> List[str]:
        return [r.name for r in self.relation_types]

    @property
    def ontology(self) -> Dict[str, Tuple[FrozenSet[str], FrozenSet[str]]]:
        return {r.name: (r.domain, r.range) for r in self.relation_types}

    def relation(self, name: str) -> RelationType | None:
        return next((r for r in self.relation_types if r.name == name), None)

    def ui_config(self) -> dict:
        """The part of the pack the frontend needs (served by GET /domain)."""
        return {
            "name":     self.name,
            "title":    self.title,
            "tagline":  self.tagline,
            "subject":  self.subject,
            "features": sorted(self.features),
            "entity_types": [
                {"name": t.name, "group": t.group, "description": t.description,
                 "slot": t.slot, "shape": t.shape}
                for t in self.entity_types
            ],
            "relation_types": [
                {"name": r.name, "description": r.description} for r in self.relation_types
            ],
            "examples": [{"text": e.text, "kind": e.kind, "icon": e.icon} for e in self.examples],
        }
