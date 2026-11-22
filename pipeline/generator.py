"""
pipeline/generator.py
Stage 3 — LLM answer generation with inline citations.
"""

from __future__ import annotations
from typing import List, Optional

from llm import chat
from domains import get_domain

_PROMPT_ALIASES = {'SYSTEM_PROMPT': 'generator_system'}


def __getattr__(name: str):
    # Old module-level prompt names, read from the active domain pack
    if name in _PROMPT_ALIASES:
        return getattr(get_domain().prompts, _PROMPT_ALIASES[name])
    raise AttributeError(name)


# SYSTEM_PROMPT: moved to the domain pack (domains/<name>.py)

USER_TEMPLATE = """Context:
{context}

Question: {query}

Answer (with inline citations):"""


PARTS_TEMPLATE = """

The question has these parts. Address EACH one, in order, using the context.
If the context has nothing for a part, say so for that part only:
{parts}"""


def generate_answer(
    query:          str,
    fused_context:  str,
    provider:       str = "auto",
    required_parts: Optional[List[str]] = None,
) -> str:
    """
    Generate a grounded answer using the fused context.

    Args:
        query:          Original user query
        fused_context:  Output of reranker.fuse_and_rerank()
        provider:       "auto" | "gemini" | "groq" | "openai" | "ollama"
        required_parts: Parts of a multi-part question the answer must cover
                        (set by the completeness check when it regenerates)

    Returns:
        Answer string with inline citations
    """
    prompt = USER_TEMPLATE.format(context=fused_context, query=query)
    if required_parts:
        parts = "\n".join(f"{i}. {p}" for i, p in enumerate(required_parts, 1))
        prompt = prompt.replace("\n\nAnswer (with inline citations):",
                                PARTS_TEMPLATE.format(parts=parts) +
                                "\n\nAnswer (with inline citations):")
    return chat(get_domain().prompts.generator_system, prompt, provider=provider,
                max_tokens=1024, temperature=0.1)
