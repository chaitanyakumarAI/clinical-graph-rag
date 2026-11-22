"""pipeline/entity_linker.py — fuzzy tier and per-domain caches."""

import pytest

from domains import use_domain
from pipeline import entity_linker as el


class FakeNeo4j:
    def __init__(self, names_by_label):
        self.names_by_label = names_by_label
        self.calls = 0

    def run_query(self, cypher, params=None):
        self.calls += 1
        return [{"name": n, "label": label, "aliases": []}
                for label, names in self.names_by_label.items()
                if label in params["labels"] for n in names]


@pytest.fixture(autouse=True)
def no_embedding_tier(monkeypatch):
    el.invalidate_cache()
    monkeypatch.setattr(el._EmbeddingLinker, "build_index", lambda self, names: None)
    yield
    el.invalidate_cache()


DEVICE_GRAPH = {"Setting": ["Quick 30 Program"], "Component": ["RAM module", "Drain pump"],
                "ErrorCode": ["E21", "Blinking red LED"], "Problem": ["Water does not drain"]}


def _linked(names, client):
    return {r["query_term"]: r["neo4j_name"] for r in el.link_entities(names, client)}


def test_short_names_match_whole_words_only():
    with use_domain("devices"):
        got = _linked(["ram", "led", "e21", "drain pumps"], FakeNeo4j(DEVICE_GRAPH))
    assert got["ram"] == "RAM module"                  # not "Quick 30 Program"
    assert got["led"] == "Blinking red LED"            # whole word
    assert got["e21"] == "E21"                         # exact tier
    assert got["drain pumps"] == "Drain pump"          # long names keep partial matching


def test_short_name_inside_a_longer_word_is_not_linked():
    with use_domain("devices"):
        assert _linked(["ram"], FakeNeo4j({"Setting": ["Quick 30 Program"]})) == {}


def test_each_domain_links_against_its_own_graph():
    client = FakeNeo4j({**DEVICE_GRAPH, "Drug": ["Metformin"]})
    with use_domain("devices"):
        assert _linked(["metformin"], client) == {}    # medical node invisible here
    assert _linked(["metformin"], client) == {"metformin": "Metformin"}   # medical (test default)
