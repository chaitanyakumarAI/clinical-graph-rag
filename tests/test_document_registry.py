"""graph/document_registry.py — source-map cache and per-domain documents."""

import pytest

from domains import use_domain
from graph import document_registry as reg


class FakeNeo4j:
    def __init__(self, rows=None):
        self.rows = rows if rows is not None else [{"tmp_id": "tmpab12", "filename": "guide.pdf"}]
        self.calls = []

    def run_query(self, cypher, params=None):
        self.calls.append((cypher, params or {}))
        return self.rows


@pytest.fixture(autouse=True)
def fresh_cache():
    reg.invalidate_source_map()
    yield
    reg.invalidate_source_map()


def test_source_map_is_cached_until_documents_change():
    fake = FakeNeo4j()
    assert reg.get_source_map(fake) == {"tmpab12": "guide.pdf"}
    assert reg.get_source_map(fake) == {"tmpab12": "guide.pdf"}
    assert len(fake.calls) == 1                         # second query served from the cache

    reg.register_document("abc", "manual.pdf", FakeNeo4j([]))   # adding a document invalidates
    reg.get_source_map(fake)
    assert len(fake.calls) == 2


def test_source_map_expires(monkeypatch):
    fake = FakeNeo4j()
    reg.get_source_map(fake)
    monkeypatch.setattr(reg, "SOURCE_MAP_TTL_SECONDS", 0)  # e.g. run_stage1.py wrote meanwhile
    reg.get_source_map(fake)
    assert len(fake.calls) == 2


def test_documents_are_registered_and_listed_per_domain():
    fake = FakeNeo4j([])
    with use_domain("devices"):
        doc = reg.register_document("abc", "washer.pdf", fake)
        reg.list_documents(fake)
    assert doc["domain"] == "devices"
    assert fake.calls[0][1]["domain"] == "devices"
    assert fake.calls[1][1] == {"domain": "devices", "legacy": "medical"}   # old docs count as medical
