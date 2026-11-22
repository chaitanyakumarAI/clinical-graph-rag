"""ingestion/entity_extractor.py — validation filters and the per-chunk cache."""

import json
import pathlib
from dataclasses import replace

import pytest

import domains
from ingestion import entity_extractor as ex

TEXT = ("Metformin is first-line treatment for Type 2 Diabetes. "
        "It can cause lactic acidosis in patients with renal impairment.")
CHUNK = {"chunk_id": "c1", "source": "guide", "page": 3, "chunk_index": 0, "text": TEXT}
REPLY = {
    "entities": [
        {"type": "Drug", "name": "Metformin", "confidence": 0.98},
        {"type": "Disease", "name": "Type 2 Diabetes", "aliases": ["T2DM"], "confidence": 0.97},
        {"type": "SideEffect", "name": "Lactic Acidosis", "confidence": 0.9},
        {"type": "Drug", "name": "Insulin Glargine", "confidence": 0.95},       # not in text
        {"type": "Planet", "name": "Mars", "confidence": 0.99},                  # unknown type
        {"type": "Drug", "name": "Renal", "confidence": 0.2},                    # low confidence
    ],
    "relations": [
        {"subject_type": "Drug", "subject": "Metformin", "predicate": "treats",
         "object_type": "Disease", "object": "Type 2 Diabetes", "confidence": 0.95},
        {"subject_type": "Drug", "subject": "Metformin", "predicate": "CAUSES",
         "object_type": "SideEffect", "object": "Lactic Acidosis", "confidence": 0.9},
        {"subject_type": "Disease", "subject": "Type 2 Diabetes", "predicate": "TREATS",    # wrong direction
         "object_type": "Drug", "object": "Metformin", "confidence": 0.9},
        {"subject_type": "Drug", "subject": "Metformin", "predicate": "CAUSES",
         "object_type": "SideEffect", "object": "Nausea", "confidence": 0.3},            # hedged
    ],
}


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("EXTRACTION_MODEL", "model-a")
    return tmp_path


def test_validation_drops_ungrounded_unknown_and_invalid_items(cache_dir, monkeypatch, fake_llm):
    monkeypatch.setattr(ex, "chat_json", fake_llm(REPLY))

    result = ex.extract_from_chunk(CHUNK)

    assert [e.name for e in result.entities] == ["Metformin", "Type 2 Diabetes", "Lactic Acidosis"]
    assert [(r.subject, r.predicate, r.object) for r in result.relations] == [
        ("Metformin", "TREATS", "Type 2 Diabetes"),          # predicate normalised to upper case
        ("Metformin", "CAUSES", "Lactic Acidosis"),
    ]
    assert (result.chunk_id, result.page) == ("c1", 3)


def test_second_run_is_served_from_cache(cache_dir, monkeypatch, fake_llm):
    llm = fake_llm(REPLY)                     # only one reply available
    monkeypatch.setattr(ex, "chat_json", llm)

    first = ex.extract_from_chunk(CHUNK)
    second = ex.extract_from_chunk(CHUNK)     # would raise if it called the LLM again

    assert len(llm.calls) == 1
    assert second.entities == first.entities and second.relations == first.relations
    assert len(list(cache_dir.iterdir())) == 1


def test_changing_the_model_invalidates_the_cache(cache_dir, monkeypatch, fake_llm):
    llm = fake_llm(REPLY, {"entities": [], "relations": []})
    monkeypatch.setattr(ex, "chat_json", llm)

    ex.extract_from_chunk(CHUNK)
    monkeypatch.setenv("EXTRACTION_MODEL", "model-b")
    result = ex.extract_from_chunk(CHUNK)

    assert len(llm.calls) == 2                # stale model-a result not reused
    assert result.entities == []


def test_fingerprint_tracks_prompt_and_thresholds(cache_dir, monkeypatch):
    base = ex._cache_fingerprint()
    assert ex._cache_fingerprint() == base                       # deterministic

    pack = domains.DOMAINS["medical"]
    edited = replace(pack, prompts=replace(pack.prompts,
                                           extraction_system=pack.prompts.extraction_system + "\nNew rule."))
    monkeypatch.setitem(domains.DOMAINS, "medical", edited)
    assert ex._cache_fingerprint() != base

    monkeypatch.undo()
    monkeypatch.setenv("DOMAIN", "medical")
    monkeypatch.setattr(ex, "CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("EXTRACTION_MODEL", "model-a")
    assert ex._cache_fingerprint() == base
    monkeypatch.setattr(ex, "MIN_RELATION_CONFIDENCE", 0.7)
    assert ex._cache_fingerprint() != base


def test_each_domain_has_its_own_fingerprint(cache_dir):
    medical = ex._cache_fingerprint()
    with domains.use_domain("devices"):
        assert ex._cache_fingerprint() != medical   # a device run never reuses medical results
    assert ex._cache_fingerprint() == medical


def test_reversed_relation_is_swapped_not_dropped(cache_dir, monkeypatch, fake_llm):
    reply = {"entities": REPLY["entities"][:3], "relations": [
        {"subject_type": "SideEffect", "subject": "Lactic Acidosis", "predicate": "CAUSES",
         "object_type": "Drug", "object": "Metformin", "confidence": 0.9},           # backwards
        {"subject_type": "Disease", "subject": "Type 2 Diabetes", "predicate": "TREATS",
         "object_type": "Drug", "object": "Metformin", "confidence": 0.8},           # backwards
        {"subject_type": "Drug", "subject": "Metformin", "predicate": "TREATS",
         "object_type": "Disease", "object": "Type 2 Diabetes", "confidence": 0.95}, # same fact
    ]}
    monkeypatch.setattr(ex, "chat_json", fake_llm(reply))

    result = ex.extract_from_chunk(CHUNK)

    assert [(r.subject, r.predicate, r.object, r.confidence) for r in result.relations] == [
        ("Metformin", "CAUSES", "Lactic Acidosis", 0.9),
        ("Metformin", "TREATS", "Type 2 Diabetes", 0.95),      # duplicate merged, highest kept
    ]
    assert result.relations[0].subject_type == "Drug"


def test_cache_keeps_the_raw_reply_and_validates_on_load(cache_dir, monkeypatch, fake_llm):
    monkeypatch.setattr(ex, "chat_json", fake_llm(REPLY))
    ex.extract_from_chunk(CHUNK)

    stored = json.loads(next(cache_dir.iterdir()).read_text(encoding="utf-8"))
    assert stored["raw"] is True
    assert len(stored["entities"]) == len(REPLY["entities"])      # nothing filtered out yet

    # A change to the validation code applies to cached replies without another LLM call
    original = ex._is_grounded
    monkeypatch.setattr(ex, "_is_grounded",
                        lambda name, aliases, text: name != "Lactic Acidosis" and original(name, aliases, text))
    monkeypatch.setattr(ex, "chat_json", fake_llm())               # would raise if called
    result = ex.extract_from_chunk(CHUNK)
    assert [e.name for e in result.entities] == ["Metformin", "Type 2 Diabetes"]


def test_cache_files_from_before_raw_caching_still_load(cache_dir, monkeypatch, fake_llm):
    monkeypatch.setattr(ex, "chat_json", fake_llm())               # no LLM allowed
    fp = ex._cache_fingerprint()
    old_format = {"fingerprint": fp,
                  "entities": [{"type": "Drug", "name": "Metformin", "aliases": [], "confidence": 0.98}],
                  "relations": []}
    pathlib.Path(ex._cache_path(TEXT, fp)).write_text(json.dumps(old_format), encoding="utf-8")

    result = ex.extract_from_chunk(CHUNK)
    assert [e.name for e in result.entities] == ["Metformin"]


def test_cache_path_depends_on_text_and_fingerprint():
    assert ex._cache_path("abc", "f1") == ex._cache_path("  abc \n", "f1")   # whitespace-insensitive
    assert ex._cache_path("abc", "f1") != ex._cache_path("abd", "f1")
    assert ex._cache_path("abc", "f1") != ex._cache_path("abc", "f2")


def test_malformed_reply_is_retried_then_skipped_without_caching(cache_dir, monkeypatch, fake_llm):
    llm = fake_llm(ValueError("bad json"), ValueError("bad json again"))
    monkeypatch.setattr(ex, "chat_json", llm)

    result = ex.extract_from_chunk(CHUNK)

    assert len(llm.calls) == 2 and result.entities == []
    assert list(cache_dir.iterdir()) == []     # a failure must not be cached as "nothing found"
