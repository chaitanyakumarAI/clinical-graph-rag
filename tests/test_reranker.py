"""pipeline/reranker.py — graph triples are scored as sentences."""

from domains import use_domain
from pipeline import reranker


def test_verbalize_uses_the_domains_verbs():
    assert reranker._verbalize("Metformin --[TREATS]--> Type 2 Diabetes [guide.pdf, p.2]") == \
        "Metformin treats Type 2 Diabetes [guide.pdf, p.2]"
    with use_domain("devices"):
        assert reranker._verbalize("E21 --[INDICATES]--> Clogged drain filter") == \
            "E21 indicates Clogged drain filter"
        assert reranker._verbalize("A --[UNKNOWN_REL]--> B") == "A unknown rel B"


def test_only_the_scored_text_changes(monkeypatch):
    scored = []
    monkeypatch.setattr(reranker, "_score_candidates",
                        lambda q, texts: scored.extend(texts) or [0.5] * len(texts))
    graph = [{"path_text": "Metformin --[TREATS]--> Type 2 Diabetes", "confidence": 0.9}]
    docs = [{"text": "Metformin is first-line.", "source": "guide.pdf", "page": 1, "score": 0.7}]

    ranked, context = reranker.fuse_and_rerank("q", graph, docs)

    assert "Metformin treats Type 2 Diabetes" in scored
    assert "Metformin is first-line." in scored
    assert "Metformin --[TREATS]--> Type 2 Diabetes" in context   # the answer LLM sees the original
