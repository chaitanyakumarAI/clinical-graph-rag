"""POST /ingest — uploads are checked before anything is parsed or sent to an LLM."""

import pytest
from fastapi.testclient import TestClient

from backend import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "get_neo4j", lambda: pytest.fail("must reject before touching Neo4j"))
    return TestClient(main.app)


def _upload(client, name, data):
    return client.post("/ingest", files={"file": (name, data, "application/pdf")})


def test_wrong_extension_is_rejected(client):
    assert _upload(client, "notes.txt", b"%PDF-1.7 ...").status_code == 400


def test_renamed_non_pdf_is_rejected(client):
    r = _upload(client, "manual.pdf", b"PK\x03\x04 this is a zip file")
    assert r.status_code == 400
    assert "%PDF" in r.json()["detail"]


def test_upload_over_the_limit_is_413(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.001")          # about 1 KB
    r = _upload(client, "manual.pdf", b"%PDF-1.7 " + b"x" * 5000)
    assert r.status_code == 413
    assert "MAX_UPLOAD_MB" in r.json()["detail"]
