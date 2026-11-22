"""
ingestion/entity_extractor.py
Stage 1 — LLM-assisted entity and relation extraction from text chunks.

The LLM provider (Gemini / Groq / OpenAI / local Ollama) is chosen in
llm/client.py, which also handles rate limiting and retries.

Long PDFs on free-tier APIs:
  - Every chunk's result is cached on disk (.cache/extractions/), so if a run
    stops because the daily quota is used up, re-running resumes where it
    stopped instead of paying for the same chunks again.
  - Set EXTRACTION_MODEL to use a cheaper/higher-quota model just for bulk
    extraction (e.g. llama-3.1-8b-instant on Groq) while answers still use
    the default model.

Entity/relation types and prompts come from the active domain pack (domains/).

Phase 1 enhancements (medical pack):
  - Expanded entity schema: +Gene, Protein, Pathway, Compound, CellType,
    MolecularFunction, BiologicalProcess
  - Entity-level confidence scores (not just relation-level)
  - Expanded relation schema: +TARGETS, REGULATES, INHIBITS, ACTIVATES,
    LEADS_TO, BIOMARKER_FOR, EXPRESSED_IN, PARTICIPATES_IN
  - ExtractionResult now carries page and paragraph_index for full provenance
"""

from __future__ import annotations
import hashlib
import json
import os
import re
from typing import List, Dict, Optional

import openai
from pydantic import BaseModel, field_validator
from dotenv import load_dotenv

from domains import get_domain
from ingestion.ontology_validator import validate_triple as _validate_triple
from llm import RateLimitExhausted, chat_json, model_for, resolve_provider

load_dotenv()

# ── Schema ────────────────────────────────────────────────────────────────────

# Entity and relation types come from the active domain pack (domains/).
# Read at call time, so the same process can extract for any domain.

def valid_entity_types() -> set:
    return set(get_domain().entity_names)


def valid_relation_types() -> set:
    return set(get_domain().relation_names)


def __getattr__(name: str):
    # Old module-level names, evaluated for the active domain at access time
    if name == "VALID_ENTITY_TYPES":
        return valid_entity_types()
    if name == "VALID_RELATION_TYPES":
        return valid_relation_types()
    if name == "SYSTEM_PROMPT":
        return get_domain().prompts.extraction_system
    if name == "USER_PROMPT_TEMPLATE":
        return get_domain().prompts.extraction_user
    raise AttributeError(name)


class ExtractedEntity(BaseModel):
    type: str
    name: str
    aliases: List[str] = []
    confidence: float = 0.8   # Phase 1: entity-level confidence

    @field_validator("type")
    @classmethod
    def validate_type(cls, v):
        if v not in valid_entity_types():
            raise ValueError(f"Unknown entity type: {v}")
        return v

    @field_validator("confidence")
    @classmethod
    def clamp_confidence(cls, v):
        return max(0.0, min(1.0, float(v)))


class ExtractedRelation(BaseModel):
    subject_type: str
    subject: str
    predicate: str
    object_type: str
    object: str
    confidence: float = 0.8

    @field_validator("predicate")
    @classmethod
    def validate_predicate(cls, v):
        v = v.upper().replace(" ", "_")
        if v not in valid_relation_types():
            v = "RELATED_TO"  # graceful fallback
        return v

    @field_validator("confidence")
    @classmethod
    def clamp_confidence(cls, v):
        return max(0.0, min(1.0, float(v)))


class ExtractionResult(BaseModel):
    entities:        List[ExtractedEntity]  = []
    relations:       List[ExtractedRelation] = []
    chunk_id:        str = ""
    source:          str = ""
    page:            int = 0          # Phase 1: provenance
    paragraph_index: int = 0          # Phase 1: provenance


# ── Validation ────────────────────────────────────────────────────────────────

# Minimum confidence thresholds — entities/relations below these are dropped
MIN_ENTITY_CONFIDENCE   = 0.40
MIN_RELATION_CONFIDENCE = 0.50


def _is_grounded(name: str, aliases: List[str], text: str) -> bool:
    """
    Return True if the entity name (or any alias) appears in the source text.
    Prevents hallucinated entities from entering the knowledge graph.

    Checks (in order):
      1. Exact substring match (case-insensitive)
      2. Alias substring match
      3. All significant words of the name appear (for long multi-word names)
    """
    text_l = text.lower()
    if name.lower() in text_l:
        return True
    for alias in aliases:
        if alias and alias.lower() in text_l:
            return True
    # Fuzzy: require all significant words (≥4 chars) to appear
    words = [w for w in re.split(r'\W+', name.lower()) if len(w) >= 4]
    if len(words) >= 2 and all(w in text_l for w in words):
        return True
    return False


def _check_types(rel: "ExtractedRelation") -> Optional["ExtractedRelation"]:
    """
    Check the (subject_type, predicate, object_type) triple against the ontology.

    Returns the relation if it is valid, the relation with subject and object
    swapped if only its direction is wrong (e.g. "Type 2 Diabetes TREATS
    Metformin": TREATS needs a drug as subject, so the LLM just wrote it the
    wrong way round), or None if it cannot be made valid.
    Missing types always pass (conservative — don't block when LLM omits types).
    """
    result = _validate_triple(rel.subject_type, rel.predicate, rel.object_type)
    if result.is_valid:
        return rel
    if result.suggested_predicate:
        print(f"  [ontology] direction reversed, swapped: "
              f"{rel.subject_type}→{rel.predicate}→{rel.object_type}")
        return rel.model_copy(update={
            "subject": rel.object, "subject_type": rel.object_type,
            "object": rel.subject, "object_type": rel.subject_type,
        })
    return None


def _is_type_consistent(rel: "ExtractedRelation") -> bool:
    """True if the triple is valid as written (kept for callers of the old helper)."""
    return _validate_triple(rel.subject_type, rel.predicate, rel.object_type).is_valid



# The extraction prompts are in the domain pack: prompts.extraction_system and
# prompts.extraction_user (formatted with the chunk text).

# Output budget per chunk. Providers count max_tokens against the per-minute
# token limit, so a smaller value lets more chunks through per minute.
EXTRACTION_MAX_TOKENS = int(os.getenv("EXTRACTION_MAX_TOKENS", 2048))

# Retries for a malformed (non-JSON) reply. Rate limits are retried in llm/.
MALFORMED_REPLY_RETRIES = 1


# ── Disk cache (lets an interrupted long-PDF run resume for free) ─────────────

CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "extractions"
)


def _extraction_model(provider: str) -> str:
    """The model that would extract this chunk (EXTRACTION_MODEL or the provider default)."""
    if os.getenv("EXTRACTION_MODEL"):
        return os.environ["EXTRACTION_MODEL"]
    try:
        return model_for(resolve_provider(provider))
    except (EnvironmentError, ValueError):
        return "unconfigured"


def _cache_fingerprint(provider: str = "auto") -> str:
    """
    Hash of everything besides the chunk text that shapes a cached result:
    the model, the domain's prompts, allowed types and ontology, and the confidence
    thresholds. Changing any of them changes every cache key, so stale
    extractions are never reused. (The cache now stores the raw LLM reply and
    validates it on load, so validation changes need no new key; ontology and
    thresholds stay in the key so caches written before that still hit.)
    """
    pack = get_domain()
    settings = {
        "model":      _extraction_model(provider),
        "prompts":    [pack.prompts.extraction_system, pack.prompts.extraction_user],
        "types":      [sorted(pack.entity_names), sorted(pack.relation_names)],
        "ontology":   {p: [sorted(d), sorted(r)] for p, (d, r) in sorted(pack.ontology.items())},
        "thresholds": [MIN_ENTITY_CONFIDENCE, MIN_RELATION_CONFIDENCE],
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _cache_path(text: str, fingerprint: str) -> str:
    key = f"{fingerprint}\n{text.strip()}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return os.path.join(CACHE_DIR, f"{digest}.json")


def _load_cached(text: str, fingerprint: str) -> Optional[dict]:
    """
    Return the cached {"entities": [...], "relations": [...]} for this text, if any.

    New entries hold the raw LLM reply; older ones hold already-validated
    results. Both have the same shape and are validated again on load.
    """
    path = _cache_path(text, fingerprint)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _save_cached(text: str, fingerprint: str, raw: dict) -> None:
    """Store the raw LLM reply, so validation can change without paying for it again."""
    entities  = raw.get("entities")
    relations = raw.get("relations")
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(_cache_path(text, fingerprint), "w", encoding="utf-8") as f:
            json.dump({
                "fingerprint": fingerprint,
                "raw":         True,
                "entities":  entities  if isinstance(entities, list)  else [],
                "relations": relations if isinstance(relations, list) else [],
            }, f, indent=2)
    except OSError as e:
        print(f"  [cache] warning: could not save cache: {e}")


# ── LLM call + validation ─────────────────────────────────────────────────────

def _call_llm(text: str, provider: str = "auto") -> dict:
    prompts = get_domain().prompts
    return chat_json(
        prompts.extraction_system,
        prompts.extraction_user.format(text=text),
        provider=provider,
        model=os.getenv("EXTRACTION_MODEL") or None,
        max_tokens=EXTRACTION_MAX_TOKENS,
    )


def _parse_and_validate(raw: dict, text: str, quiet: bool = False):
    """Turn raw LLM JSON into validated entities and relations."""
    entities_raw: List[ExtractedEntity] = []
    for e in raw.get("entities", []):
        try:
            entities_raw.append(ExtractedEntity(**e))
        except Exception:
            pass   # unknown type / malformed item — skip it

    relations_raw: List[ExtractedRelation] = []
    for r in raw.get("relations", []):
        try:
            relations_raw.append(ExtractedRelation(**r))
        except Exception:
            pass

    entities = [
        ent for ent in entities_raw
        if ent.confidence >= MIN_ENTITY_CONFIDENCE          # 1. confidence threshold
        and _is_grounded(ent.name, ent.aliases, text)       # 2. must appear in the text
    ]
    # Relation endpoints are deliberately NOT grounding-checked: measured on the
    # medical cache, that dropped 12 of 173 relations, nearly all true facts
    # stated through a pronoun ("It also treats heart failure") or in other
    # words ("pregnant patients" for "pregnancy").
    relations: List[ExtractedRelation] = []
    seen: Dict[tuple, int] = {}
    for rel in relations_raw:
        if rel.confidence < MIN_RELATION_CONFIDENCE:        # 3. confidence threshold
            continue
        rel = _check_types(rel)                             # 4. ontology-valid (swap if reversed)
        if rel is None:
            continue
        key =(rel.subject.lower(), rel.predicate, rel.object.lower())
        if key in seen:                                     # a swap can duplicate a triple
            i = seen[key]
            if rel.confidence > relations[i].confidence:
                relations[i] = rel
            continue
        seen[key] = len(relations)
        relations.append(rel)

    if not quiet and (len(entities) < len(entities_raw) or len(relations) < len(relations_raw)):
        print(f"  [validate] entities {len(entities_raw)}→{len(entities)}, "
              f"relations {len(relations_raw)}→{len(relations)}")
    return entities, relations


# ── Main Extractor ────────────────────────────────────────────────────────────

def extract_from_chunk(
    chunk:     Dict,
    provider:  str = "auto",
    use_cache: bool = True,
) -> ExtractionResult:
    """
    Run LLM extraction on a single chunk dict.

    Args:
        chunk:     A chunk dict from chunker.chunk_pages()
        provider:  "auto" | "gemini" | "groq" | "openai" | "ollama"
        use_cache: Reuse / store results in .cache/extractions/

    Returns:
        ExtractionResult with validated entities and relations, plus provenance.
        Empty if the LLM keeps returning unusable JSON for this chunk.

    Raises:
        RateLimitExhausted: the provider's quota is used up — stop the whole run.
        openai.APIError:    e.g. invalid API key or unknown model — also fatal.
    """
    text   = chunk["text"]
    result = ExtractionResult(
        chunk_id        = chunk["chunk_id"],
        source          = chunk["source"],
        page            = chunk.get("page", 0),
        paragraph_index = chunk.get("chunk_index", 0),
    )

    fingerprint = _cache_fingerprint(provider) if use_cache else ""
    cached = _load_cached(text, fingerprint) if use_cache else None
    if cached is not None:
        result.entities, result.relations = _parse_and_validate(cached, text, quiet=True)
        return result

    # Only a bad reply (invalid / truncated JSON) is worth retrying here.
    # Anything else — exhausted quota, wrong API key, unknown model — would
    # fail the same way for every chunk, so it propagates and stops the run.
    for attempt in range(MALFORMED_REPLY_RETRIES + 1):
        try:
            raw = _call_llm(text, provider)
            break
        except (ValueError, openai.BadRequestError) as exc:
            if attempt == MALFORMED_REPLY_RETRIES:
                print(f"\n  [extractor] Skipping chunk {result.chunk_id}: {exc}")
                return result
            print(f"\n  [extractor] Bad reply for chunk {result.chunk_id} ({exc}), retrying …")

    if use_cache:
        _save_cached(text, fingerprint, raw)
    result.entities, result.relations = _parse_and_validate(raw, text)
    return result


def extract_from_chunks(
    chunks:    List[Dict],
    provider:  str = "auto",
    use_cache: bool = True,
) -> List[ExtractionResult]:
    """
    Run extraction on all chunks with progress reporting.

    Pacing is automatic (see llm/rate_limiter.py), so there is no fixed delay
    between calls and cached chunks cost nothing.

    Raises:
        RateLimitExhausted: quota used up. Chunks finished so far are cached,
                            so simply re-running later resumes from here.
    """
    results: List[ExtractionResult] = []
    total = len(chunks)
    print(f"[extractor] Extracting {total} chunks (provider={provider}, cache={use_cache})")

    for i, chunk in enumerate(chunks, 1):
        print(f"[extractor] Chunk {i}/{total} (id={chunk['chunk_id']}, "
              f"page={chunk.get('page', 0)}, ~{chunk.get('token_count', 0)} tok)", end=" ")
        try:
            result = extract_from_chunk(chunk, provider=provider, use_cache=use_cache)
        except RateLimitExhausted:
            print(f"\n[extractor] ⛔ Stopped at chunk {i}/{total}: rate limit exhausted. "
                  f"{i - 1} chunks are cached — run again later to resume.")
            raise
        print(f"→ {len(result.entities)} entities, {len(result.relations)} relations")
        results.append(result)

    total_entities  = sum(len(r.entities)  for r in results)
    total_relations = sum(len(r.relations) for r in results)
    print(f"\n[extractor] Done: {total_entities} entities, {total_relations} relations "
          f"from {total} chunks")
    return results


if __name__ == "__main__":
    # Quick test on a hardcoded sample covering both clinical and molecular entities
    sample = {
        "chunk_id":    "test_001",
        "page":        1,
        "chunk_index": 0,
        "token_count": 80,
        "source":      "test",
        "text": (
            "Metformin is the first-line treatment for Type 2 Diabetes. "
            "It activates AMPK (AMP-activated protein kinase), which inhibits "
            "hepatic glucose production. Metformin can cause GI upset and, rarely, "
            "lactic acidosis in patients with renal impairment. It is contraindicated "
            "for patients with severe chronic kidney disease."
        ),
    }
    from domains import use_domain
    with use_domain("medical"):
        result = extract_from_chunk(sample, use_cache=False)
    print(json.dumps(result.model_dump(), indent=2))
