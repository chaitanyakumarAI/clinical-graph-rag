"""pipeline/graph_retriever.py — intent-aware retrieval in both directions, with a fallback."""

from pipeline import graph_retriever as gr


def _row(source, relation, target, **extra):
    row = {"source": source, "source_label": "Drug", "source_conf": 0.9, "source_pages": [1],
           "source_umls": "", "source_mesh": "", "relation": relation, "rel_conf": 0.9,
           "sources": ["guide"], "pages": [1], "stage": "base_graph", "target": target,
           "target_label": "Disease", "target_conf": 0.9, "doc_source": "guide", "doc_page": 1,
           "excerpt": "Metformin treats type 2 diabetes."}
    row.update(extra)
    return row


class FakeNeo4j:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def run_query(self, cypher, params=None):
        self.calls.append((cypher, params or {}))
        return self.results.pop(0) if self.results else []


def test_relation_pointing_into_the_seed_is_found():
    # "What drugs treat type 2 diabetes?" seeds on the disease; TREATS points into it
    fake = FakeNeo4j([_row("Metformin", "TREATS", "Type 2 Diabetes")])
    sg, _ = gr.retrieve_subgraph([{"neo4j_name": "Type 2 Diabetes"}], "hybrid_single", fake,
                                 target_relations=["TREATS"], target_labels=["Drug"])

    cypher, params = fake.calls[0]
    assert "-[r:TREATS]-(other)" in cypher                       # no direction arrow
    assert "labels(other) WHERE lbl IN $target_labels" in cypher  # label of the far end
    assert "startNode(r) AS a, endNode(r) AS b" in cypher         # edge keeps its direction
    assert params["entity_labels"] == gr._entity_labels()         # active domain only
    assert sg.intent_aware
    assert [(e.source, e.relation, e.target) for e in sg.edges] == [
        ("Metformin", "TREATS", "Type 2 Diabetes")]


def test_empty_intent_query_falls_back_to_induced_subgraph():
    induced = _row("Metformin", "CAUSES", "Lactic Acidosis")
    fake = FakeNeo4j([], [induced], [])          # targeted → nothing; induced → one edge; evidence ids
    sg, _ = gr.retrieve_subgraph([{"neo4j_name": "Metformin"}], "hybrid_single", fake,
                                 target_relations=["TREATS"], target_labels=["Disease"])

    assert len(fake.calls) == 3
    assert "WITH collect(DISTINCT n) AS node_set" in fake.calls[1][0]   # the induced query
    assert not sg.intent_aware
    assert [(e.source, e.target) for e in sg.edges] == [("Metformin", "Lactic Acidosis")]
