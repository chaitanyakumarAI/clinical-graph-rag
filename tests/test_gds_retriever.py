"""pipeline/gds_retriever.py — per-request projections limited to the domain's graph."""

from pipeline import gds_retriever


class FakeGDS:
    def __init__(self):
        self.projected, self.dropped = [], []

    def check_available(self):
        return True

    def project_graph(self, name, node_labels=None, rel_types=None):
        self.projected.append((name, node_labels, rel_types))

    def drop_projection(self, name, silent=False):
        self.dropped.append(name)

    def node_similarity(self, name, projection, top_k=4):
        assert projection == self.projected[-1][0]
        return [{"name": "Glipizide", "label": "Drug", "similarity": 0.5}]

    def pagerank(self, projection, top_k=6):
        assert projection == self.projected[-1][0]
        return [{"name": "Metformin", "label": "Drug", "score": 1.2}]


def test_each_request_projects_and_drops_its_own_graph(monkeypatch):
    schema = {"node_labels": ["Drug", "Disease"], "relation_types": ["TREATS"], "node_properties": {}}
    monkeypatch.setattr("graph.schema_inspector.get_live_schema", lambda client: schema)
    linked = [{"neo4j_name": "Metformin"}]

    runs = []
    for _ in range(2):
        gds = FakeGDS()
        out = gds_retriever.retrieve_gds_context(linked, "gds_augmented", object(), gds_client=gds)
        assert out, "similarity and PageRank results expected"
        name, labels, rels = gds.projected[0]
        assert labels == ["Drug", "Disease"] and rels == ["TREATS"]   # not '*': no Chunk nodes
        assert gds.dropped == [name]                                  # cleaned up afterwards
        runs.append(name)

    assert runs[0] != runs[1]          # concurrent requests cannot drop each other's projection
    assert all(n.startswith("rag_") for n in runs)
