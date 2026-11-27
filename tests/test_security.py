"""backend/security.py: admin token, per-visitor question limits, CORS origins."""

import pytest
from fastapi.testclient import TestClient

from backend import main, security
from backend.security import SlidingWindowLimiter, cors_origins
from test_query_api import app  # noqa: F401  (fixture: /query with a faked pipeline)

TOKEN = "s3cret-token-for-tests"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("ADMIN_TOKEN", "QUERY_LIMIT_PER_MINUTE", "QUERY_LIMIT_PER_DAY",
                 "QUERY_LIMIT_GLOBAL_PER_DAY", "TRUST_PROXY_HEADERS", "CORS_ORIGINS"):
        monkeypatch.delenv(name, raising=False)
    security.query_limiter.reset()
    yield
    security.query_limiter.reset()


@pytest.fixture
def client(monkeypatch):
    import graph.document_registry as registry
    monkeypatch.setattr(main, "get_neo4j", lambda: object())
    monkeypatch.setattr(registry, "purge_legacy_documents", lambda _neo4j: {"deleted": 0})
    return TestClient(main.app)


# ── Admin token ───────────────────────────────────────────────────────────────

def test_without_a_configured_token_admin_endpoints_stay_open(client):
    assert client.post("/documents/purge-legacy").status_code == 200
    assert client.get("/domains").json()["admin_token_required"] is False


@pytest.mark.parametrize("headers, detail", [
    ({}, "needs the admin token"),
    ({"X-Admin-Token": "wrong"}, "not correct"),
])
def test_configured_token_is_required(client, monkeypatch, headers, detail):
    monkeypatch.setenv("ADMIN_TOKEN", TOKEN)
    r = client.post("/documents/purge-legacy", headers=headers)
    assert r.status_code == 401
    assert detail in r.json()["detail"]


def test_correct_token_is_accepted(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", TOKEN)
    assert client.post("/documents/purge-legacy", headers={"X-Admin-Token": TOKEN}).status_code == 200
    assert client.get("/domains").json()["admin_token_required"] is True


def test_upload_and_delete_are_protected_before_any_work(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", TOKEN)
    monkeypatch.setattr(main, "get_neo4j", lambda: pytest.fail("must reject before touching Neo4j"))
    upload = client.post("/ingest", files={"file": ("m.pdf", b"%PDF-1.7 x", "application/pdf")})
    assert upload.status_code == 401
    assert client.delete("/documents/abc123").status_code == 401


def test_reading_needs_no_token(client, monkeypatch):
    import graph.document_registry as registry
    monkeypatch.setenv("ADMIN_TOKEN", TOKEN)
    monkeypatch.setattr(registry, "list_documents", lambda _neo4j: [])
    assert client.get("/documents").status_code == 200
    assert client.get("/domain").status_code == 200


# ── Question limits ───────────────────────────────────────────────────────────

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_limiter_allows_up_to_the_limit_then_reports_the_wait():
    clock = Clock()
    lim = SlidingWindowLimiter(clock)
    rules = [("ip:a", 2, 60)]
    assert lim.check(rules) is None
    clock.now += 10
    assert lim.check(rules) is None
    clock.now += 10
    assert lim.check(rules) == 41                  # the first one leaves the window at +60
    clock.now += 41
    assert lim.check(rules) is None


def test_limiter_keys_are_independent_and_zero_means_off():
    lim = SlidingWindowLimiter(Clock())
    assert lim.check([("ip:a", 1, 60)]) is None
    assert lim.check([("ip:a", 1, 60)]) is not None
    assert lim.check([("ip:b", 1, 60)]) is None
    assert all(lim.check([("ip:a", 0, 60)]) is None for _ in range(50))


def test_a_refused_request_is_not_counted():
    lim = SlidingWindowLimiter(Clock())
    assert lim.check([("ip:a", 5, 60), ("global", 1, 86400)]) is None
    for _ in range(10):                                   # global limit refuses these
        assert lim.check([("ip:b", 5, 60), ("global", 1, 86400)]) is not None
    assert lim.check([("ip:b", 5, 60)]) is None           # ip:b still has its full allowance


def _ask(client, **headers):
    return client.post("/query", json={"question": "What is metformin?", "force_no_gds": True},
                       headers=headers)


@pytest.fixture
def query_client(app):
    """/query with every pipeline step faked (the fixture from test_query_api.py)."""
    client, fakes = app
    return client, fakes["answer"].calls


def test_questions_over_the_per_visitor_limit_get_429(query_client, monkeypatch):
    client, calls = query_client
    monkeypatch.setenv("QUERY_LIMIT_PER_MINUTE", "2")
    assert [_ask(client).status_code for _ in range(3)] == [200, 200, 429]
    r = _ask(client)
    assert int(r.headers["Retry-After"]) > 0
    assert "limit" in r.json()["detail"]
    assert len(calls) == 2                                  # refused questions never ran


def test_admin_skips_the_question_limit(query_client, monkeypatch):
    client, _ = query_client
    monkeypatch.setenv("QUERY_LIMIT_PER_MINUTE", "1")
    monkeypatch.setenv("ADMIN_TOKEN", TOKEN)
    assert [_ask(client, **{"X-Admin-Token": TOKEN}).status_code for _ in range(3)] == [200] * 3
    assert [_ask(client).status_code for _ in range(2)] == [200, 429]


def test_visitors_are_told_apart_by_x_real_ip_only_behind_the_proxy(query_client, monkeypatch):
    client, _ = query_client
    monkeypatch.setenv("QUERY_LIMIT_PER_MINUTE", "1")
    a, b = {"X-Real-IP": "203.0.113.1"}, {"X-Real-IP": "203.0.113.2"}
    # Not behind the proxy: the header is ignored, so both are the same visitor
    assert [_ask(client, **a).status_code, _ask(client, **b).status_code] == [200, 429]
    security.query_limiter.reset()
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")
    assert [_ask(client, **a).status_code, _ask(client, **b).status_code] == [200, 200]
    assert _ask(client, **a).status_code == 429


# ── CORS ──────────────────────────────────────────────────────────────────────

def test_cors_origins(monkeypatch):
    assert cors_origins() == security.DEFAULT_CORS_ORIGINS
    monkeypatch.setenv("CORS_ORIGINS", "https://a.example/, https://b.example")
    assert cors_origins() == ["https://a.example", "https://b.example"]
    monkeypatch.setenv("CORS_ORIGINS", "")
    assert cors_origins() == []


def test_admin_check_endpoint(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", TOKEN)
    assert client.post("/admin/check", headers={"X-Admin-Token": "nope"}).status_code == 401
    assert client.post("/admin/check", headers={"X-Admin-Token": TOKEN}).json() == {"ok": True}
