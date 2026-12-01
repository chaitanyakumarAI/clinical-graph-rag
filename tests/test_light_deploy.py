"""Small-server deployment (Dockerfile.render): fastembed models, the visitor's
address behind a hosting provider, the UI served by the API, cloud Qdrant."""

import sys
import types

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

import ingestion.embedder as embedder
import pipeline.reranker as reranker
from backend.main import serve_frontend
from backend.security import client_ip


# ── fake fastembed (the tests don't download models) ──────────────────────────

class FakeTextEmbedding:
    created = []

    def __init__(self, name, threads=None, enable_cpu_mem_arena=True):
        self.name, self.threads, self.arena = name, threads, enable_cpu_mem_arena
        self.batch_sizes = []
        FakeTextEmbedding.created.append(self)

    def embed(self, texts, batch_size=256):
        self.batch_sizes.append(batch_size)
        for t in texts:   # deliberately not unit length
            yield np.array([len(t), 1.0, 0.0], dtype=np.float32)


class FakeCrossEncoder:
    def __init__(self, name, threads=None, enable_cpu_mem_arena=True):
        self.name, self.arena = name, enable_cpu_mem_arena

    def rerank(self, query, documents, batch_size=64):
        return [0.0 if "drain" in d else -50.0 for d in documents]   # logits


@pytest.fixture
def fastembed(monkeypatch):
    root = types.ModuleType("fastembed")
    root.TextEmbedding = FakeTextEmbedding
    rerank = types.ModuleType("fastembed.rerank")
    cross = types.ModuleType("fastembed.rerank.cross_encoder")
    cross.TextCrossEncoder = FakeCrossEncoder
    for name, mod in [("fastembed", root), ("fastembed.rerank", rerank),
                      ("fastembed.rerank.cross_encoder", cross)]:
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(embedder, "MODEL_BACKEND", "fastembed")
    monkeypatch.setattr(embedder, "_encoders", {})
    monkeypatch.setattr(reranker, "_reranker", None)
    monkeypatch.setattr(reranker, "RERANKER_OFF", False)
    FakeTextEmbedding.created = []


def test_fastembed_encoder_matches_the_sentence_transformers_interface(fastembed, monkeypatch):
    monkeypatch.setenv("MODEL_THREADS", "1")
    enc = embedder.load_text_encoder("all-MiniLM-L6-v2")
    model = FakeTextEmbedding.created[0]
    # short names get the sentence-transformers/ prefix fastembed needs;
    # the memory arena is off and the thread count comes from MODEL_THREADS
    assert (model.name, model.threads, model.arena) == ("sentence-transformers/all-MiniLM-L6-v2", 1, False)

    vecs = enc.encode(["ab", "abcd"], batch_size=32, normalize_embeddings=True)
    assert vecs.shape == (2, 3)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    assert model.batch_sizes[-1] == embedder.FASTEMBED_BATCH     # capped: peak memory
    assert enc.encode("ab").shape == (3,)                         # one string → one vector
    assert enc.encode([]).shape == (0, 3)
    assert enc.get_sentence_embedding_dimension() == 3


def test_one_model_name_is_loaded_once_and_shared(fastembed):
    assert embedder.load_text_encoder("BAAI/bge-small-en-v1.5") is \
        embedder.load_text_encoder("BAAI/bge-small-en-v1.5")
    assert len(FakeTextEmbedding.created) == 1


def test_fastembed_reranker_scores_in_zero_to_one(fastembed):
    scores = reranker._score_candidates("washer", ["drain pump blocked", "door lock"])
    assert scores[0] == pytest.approx(0.5)       # sigmoid(0)
    assert scores[1] == pytest.approx(0.0, abs=1e-6)


def test_reranker_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(reranker, "RERANKER_OFF", True)
    monkeypatch.setattr(reranker, "_get_reranker", lambda: pytest.fail("model loaded"))
    assert reranker._score_candidates("q", ["a", "b"]) == [0.5, 0.5]


# ── visitor address behind a hosting provider ────────────────────────────────

def _request(headers, host="10.1.2.3"):
    return Request({"type": "http", "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
                    "client": (host, 1234)})


def test_client_ip_headers_in_order_of_preference(monkeypatch):
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    monkeypatch.delenv("CLIENT_IP_HEADERS", raising=False)
    both = {"CF-Connecting-IP": "203.0.113.9", "X-Forwarded-For": "198.51.100.7, 10.0.0.1"}
    assert client_ip(_request(both)) == "10.1.2.3"            # not configured: the connection
    monkeypatch.setenv("CLIENT_IP_HEADERS", "CF-Connecting-IP, X-Forwarded-For")
    assert client_ip(_request(both)) == "203.0.113.9"
    assert client_ip(_request({"X-Forwarded-For": "198.51.100.7, 10.0.0.1"})) == "198.51.100.7"
    assert client_ip(_request({})) == "10.1.2.3"


# ── the API serves the built UI ───────────────────────────────────────────────

def test_serve_frontend(tmp_path):
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    assert serve_frontend(app, str(tmp_path)) is False           # nothing built
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("console.log(1)")
    (tmp_path / "index.html").write_text("<div id=root></div>")
    (tmp_path / "favicon.svg").write_text("<svg/>")
    (tmp_path.parent / "secret.txt").write_text("no")
    assert serve_frontend(app, str(tmp_path)) is True

    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}      # API routes win
    assert client.get("/").text == "<div id=root></div>"
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert client.get("/favicon.svg").text == "<svg/>"
    assert client.get("/no/such/page").text == "<div id=root></div>"
    assert client.get("/%2e%2e/secret.txt").text == "<div id=root></div>"   # never outside the build


# ── Qdrant: a collection built with another embedding model ──────────────────

def test_qdrant_reports_an_embedding_size_mismatch(monkeypatch):
    from vector.qdrant_client import QdrantStore
    vectors = types.SimpleNamespace(size=768)
    info = types.SimpleNamespace(config=types.SimpleNamespace(params=types.SimpleNamespace(vectors=vectors)))
    store = QdrantStore.__new__(QdrantStore)
    store.collection = "device_chunks"
    store.client = types.SimpleNamespace(get_collection=lambda name: info)

    monkeypatch.setattr(embedder, "get_embedding_dim", lambda: 768)
    store._check_dimension()                                      # same size: fine
    monkeypatch.setattr(embedder, "get_embedding_dim", lambda: 384)
    with pytest.raises(RuntimeError, match="768-dim vectors .* 384-dim"):
        store._check_dimension()
