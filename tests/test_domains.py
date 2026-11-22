"""domains/ — every pack is internally consistent, and the API switches per request."""

import pytest
from fastapi.testclient import TestClient

import domains
from domains import DOMAINS, UnknownDomain, get_domain, use_domain
from ingestion.ontology_validator import validate_triple
from pipeline import query_planner

PACKS = list(DOMAINS.values())
ids = [p.name for p in PACKS]


@pytest.mark.parametrize("pack", PACKS, ids=ids)
def test_ontology_uses_only_known_types(pack):
    names = set(pack.entity_names)
    for rel in pack.relation_types:
        assert rel.domain <= names, (rel.name, rel.domain - names)
        assert rel.range <= names, (rel.name, rel.range - names)
    assert "RELATED_TO" in pack.relation_names           # extractor's fallback predicate


@pytest.mark.parametrize("pack", PACKS, ids=ids)
def test_prompts_name_every_type(pack):
    p = pack.prompts
    for t in pack.entity_names:
        assert t in p.extraction_system, f"{t} missing from the extraction prompt"
    for r in pack.relation_names:
        assert r in p.extraction_system, f"{r} missing from the extraction prompt"
        assert r in p.planner_system, f"{r} missing from the planner's allowed list"


@pytest.mark.parametrize("pack", PACKS, ids=ids)
def test_prompt_templates_format(pack):
    p = pack.prompts
    assert "chunk text" in p.extraction_user.format(text="chunk text")
    assert "SCHEMA" in p.cypher_system.format(schema_text="SCHEMA", confidence_min=0.5, max_hops=3)
    assert "Q?" in p.cypher_user.format(question="Q?", entities_text="-", route="single_hop")


@pytest.mark.parametrize("pack", PACKS, ids=ids)
def test_ui_config(pack):
    cfg = pack.ui_config()
    slots = [t["slot"] for t in cfg["entity_types"] if t["slot"]]
    assert all(1 <= s <= 8 for s in slots)
    assert len(slots) == len(set(slots))                 # a colour means one type
    assert cfg["examples"], "the empty state needs example questions"


def test_packs_keep_their_data_apart():
    labels = [set(p.entity_names) for p in PACKS]
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            assert not a & b, f"shared labels would mix graphs: {a & b}"
    assert len({p.collection for p in PACKS}) == len(PACKS)


def test_default_and_env(monkeypatch):
    monkeypatch.delenv("DOMAIN")
    assert get_domain().name == domains.DEFAULT_DOMAIN == "devices"
    monkeypatch.setenv("DOMAIN", "Medical")
    assert get_domain().name == "medical"
    monkeypatch.setenv("DOMAIN", "astrology")
    with pytest.raises(UnknownDomain):
        get_domain()


def test_use_domain_is_scoped():
    assert get_domain().name == "medical"
    with use_domain("devices") as pack:
        assert pack.name == get_domain().name == "devices"
    assert get_domain().name == "medical"


def test_ontology_follows_the_active_domain():
    assert validate_triple("Drug", "TREATS", "Disease").is_valid
    with use_domain("devices"):
        assert validate_triple("ErrorCode", "INDICATES", "Cause").is_valid
        reversed_ = validate_triple("Cause", "INDICATES", "ErrorCode")
        assert not reversed_.is_valid and reversed_.suggested_predicate == "INDICATES"
        assert not validate_triple("Tool", "RESOLVES", "Cause").is_valid


def test_planner_keeps_only_the_domains_relations():
    assert query_planner._validate_relations(["treats", "RESOLVES"]) == ["TREATS"]
    with use_domain("devices"):
        assert query_planner._validate_relations(["treats", "resolves"]) == ["RESOLVES"]
        assert query_planner._validate_labels(["Fix", "Drug"]) == ["Fix"]


def test_qdrant_collection_per_domain(monkeypatch):
    from vector.qdrant_client import active_collection
    assert active_collection() == "medical_chunks"
    with use_domain("devices"):
        assert active_collection() == "device_chunks"
    monkeypatch.setenv("QDRANT_COLLECTION_MEDICAL", "old_medical")
    assert active_collection() == "old_medical"


# ── API ───────────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    from backend import main
    return TestClient(main.app)


def test_domains_endpoint(client):
    body = client.get("/domains").json()
    assert body["default"] == "medical"                   # DOMAIN=medical in tests
    assert {d["name"] for d in body["domains"]} == {"devices", "medical"}


def test_domain_header_reaches_sync_endpoints(client):
    # /domain is a sync endpoint (runs in a worker thread): the header must still apply
    assert client.get("/domain").json()["name"] == "medical"
    devices = client.get("/domain", headers={"X-Domain": "devices"}).json()
    assert devices["name"] == "devices"
    assert "ErrorCode" in [t["name"] for t in devices["entity_types"]]
    assert client.get("/domain?domain=devices").json()["name"] == "devices"


def test_unknown_domain_is_400(client):
    r = client.get("/domain", headers={"X-Domain": "astrology"})
    assert r.status_code == 400
    assert "devices" in r.json()["detail"]
