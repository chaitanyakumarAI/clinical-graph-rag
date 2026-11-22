"""
pipeline/entity_extractor_lite.py
Phase 5 — Lightweight entity spotter for query-time use.

Used in the Qdrant-first retrieval pipeline to extract entity names
from retrieved chunks before graph traversal — so graph search starts
from semantically grounded entities rather than LLM guesses from the
raw question alone.

Unlike ingestion/entity_extractor.py (which does full NER + relations),
this module only extracts entity *names and types* — fast and cheap.
"""

from __future__ import annotations
import os
from typing import List, Dict

from llm import RateLimitExhausted, chat_json, resolve_provider
from domains import get_domain

_PROMPT_ALIASES = {'SYSTEM_PROMPT': 'spotter_system'}


def __getattr__(name: str):
    # Old module-level prompt names, read from the active domain pack
    if name in _PROMPT_ALIASES:
        return getattr(get_domain().prompts, _PROMPT_ALIASES[name])
    raise AttributeError(name)


# OpenAI's 4o is overkill for spotting names — use the mini model there.
_OPENAI_SPOTTER_MODEL = "gpt-4o-mini"

# SYSTEM_PROMPT: moved to the domain pack (domains/<name>.py)


def _call_llm(text: str, provider: str) -> dict:
    provider = resolve_provider(provider)
    model = None
    if provider == "openai" and not os.getenv("OPENAI_MODEL"):
        model = _OPENAI_SPOTTER_MODEL
    return chat_json(get_domain().prompts.spotter_system, f"Text:\n\n{text[:4000]}",
                     provider=provider, model=model, max_tokens=512)


def _scispacy_fallback(text: str) -> List[Dict]:
    """
    Zero-API fallback using scispaCy (en_core_sci_sm).
    Returns [] if scispaCy is not installed.
    """
    try:
        import spacy
        nlp = spacy.load("en_core_sci_sm")
        doc = nlp(text[:5000])
        seen = set()
        entities = []
        for ent in doc.ents:
            name = ent.text.strip()
            if name and name.lower() not in seen:
                seen.add(name.lower())
                entities.append({"name": name, "type": "Unknown"})
        return entities
    except Exception:
        return []


def spot_entities_in_chunks(
    chunks:   List[Dict],
    provider: str = "auto",
) -> List[str]:
    """
    Extract unique entity names from a list of retrieved chunk dicts.

    Args:
        chunks:   List of {text, source, page, ...} dicts from vector retrieval
        provider: "auto" | "gemini" | "groq" | "openai" | "ollama" | "scispacy"

    Returns:
        Deduplicated list of entity name strings
    """
    if not chunks:
        return []

    # Combine chunk texts (up to ~3000 chars to stay within token limits)
    combined = "\n\n---\n\n".join(
        c.get("text", "")[:600] for c in chunks[:6]
    )

    if provider == "scispacy":
        raw_entities = _scispacy_fallback(combined)
        return list({e["name"] for e in raw_entities if e["name"]})

    try:
        data = _call_llm(combined, provider)
        entities = data.get("entities", [])
        names = list({e["name"] for e in entities if e.get("name")})
        print(f"[entity_extractor_lite] Found {len(names)} entities in retrieved chunks")
        return names

    except RateLimitExhausted:
        raise
    except Exception as e:
        print(f"[entity_extractor_lite] LLM failed ({e}), trying scispaCy fallback")
        raw = _scispacy_fallback(combined)
        return list({e["name"] for e in raw if e["name"]})
