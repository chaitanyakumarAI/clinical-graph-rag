"""ingestion/chunker.py and ingestion/deduplicator.py — small unit tests."""

from domains import use_domain
from ingestion.chunker import chunk_pages, CHARS_PER_TOKEN
from ingestion.deduplicator import deduplicate, normalize_name
from ingestion.entity_extractor import ExtractedEntity, ExtractedRelation, ExtractionResult


# ── Chunker ───────────────────────────────────────────────────────────────────

def _page(n, text, source="guide"):
    return {"page": n, "text": text, "source": source}


def test_short_page_is_one_chunk_with_provenance():
    chunks = chunk_pages([_page(1, "Short page."), _page(2, "Another page.")])
    assert [(c["page"], c["chunk_index"], c["text"]) for c in chunks] == [
        (1, 0, "Short page."), (2, 0, "Another page.")]
    assert len({c["chunk_id"] for c in chunks}) == 2


def test_long_page_is_split_with_overlap_and_never_crosses_pages():
    text = "".join(f"word{i:05d} " for i in range(1000))           # 10,000 chars
    chunks = chunk_pages([_page(3, text)], chunk_tokens=200, overlap_tokens=50)
    size, overlap = 200 * CHARS_PER_TOKEN, 50 * CHARS_PER_TOKEN
    assert all(c["page"] == 3 for c in chunks)
    assert all(len(c["text"]) <= size for c in chunks)
    assert chunks[0]["text"][-overlap:].strip() in chunks[1]["text"]   # consecutive chunks overlap
    assert chunks[-1]["text"].endswith("word00999")                    # nothing lost at the end


def test_chunk_ids_are_stable():
    page = [_page(1, "x" * 5000)]
    assert [c["chunk_id"] for c in chunk_pages(page)] == [c["chunk_id"] for c in chunk_pages(page)]


# ── Deduplicator ──────────────────────────────────────────────────────────────

def _result(chunk_id, entities, relations=()):
    return ExtractionResult(chunk_id=chunk_id, source="manual", page=1,
                            entities=[ExtractedEntity(type=t, name=n, confidence=0.9) for t, n in entities],
                            relations=list(relations))


def test_typos_merge_but_different_numbers_do_not():
    with use_domain("devices"):
        entities, _ = deduplicate([_result("c1", [
            ("Device", "AquaWash 7"), ("Device", "AquaWash 8"),       # ratio 90: different models
            ("Cause", "Clogged drain filter"), ("Cause", "Cloged drain filter"),   # typo: same thing
        ])])
    names = sorted(e["name"] for e in entities)
    assert names == ["Aquawash 7", "Aquawash 8", "Clogged Drain Filter"]


def test_type_1_and_type_2_diabetes_stay_apart():
    entities, _ = deduplicate([_result("c1", [("Disease", "Type 1 Diabetes"), ("Disease", "Type 2 Diabetes")])])
    assert sorted(e["name"] for e in entities) == ["Type 1 Diabetes", "Type 2 Diabetes"]


def test_similar_names_of_different_types_stay_apart():
    with use_domain("devices"):
        entities, _ = deduplicate([_result("c1", [("Component", "Drain pump"), ("Part", "Drain pumps")])])
    assert len(entities) == 2


def test_relations_use_canonical_names():
    rel = ExtractedRelation(subject_type="Fix", subject="clean the drain filter", predicate="RESOLVES",
                            object_type="ErrorCode", object="E21", confidence=0.9)
    with use_domain("devices"):
        entities, relations = deduplicate([_result("c1", [("Fix", "Clean the drain filter"),
                                                          ("ErrorCode", "E21")], [rel])])
    assert (relations[0]["subject"], relations[0]["object"]) == ("Clean The Drain Filter", "E21")


def test_abbreviations_come_from_the_active_domain():
    assert normalize_name("t2dm") == "Type 2 Diabetes"               # medical (test default)
    with use_domain("devices"):
        assert normalize_name("wifi") == "Wi-Fi"
        assert normalize_name("t2dm") == "T2dm"                       # not a device abbreviation
