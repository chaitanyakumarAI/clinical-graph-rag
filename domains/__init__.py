"""
domains — pluggable subject areas for the Graph RAG pipeline.

    from domains import get_domain
    pack = get_domain()            # the active DomainPack
    pack.entity_names, pack.ontology, pack.prompts.generator_system, ...

Which domain is active:
  1. use_domain("medical") — set per request by the API (X-Domain header or
     ?domain=), or around any block of code (CLI, tests). It lives in a
     ContextVar, so concurrent requests for different domains never mix.
  2. otherwise the DOMAIN environment variable
  3. otherwise DEFAULT_DOMAIN ("devices")

Every pipeline module calls get_domain() at call time, never at import time,
so switching domains needs no restart.
"""

from __future__ import annotations
import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Iterator, Optional

from domains.base import DomainPack, EntityType, Example, Prompts, RelationType
from domains.devices import PACK as _DEVICES
from domains.medical import PACK as _MEDICAL

DEFAULT_DOMAIN = "devices"

DOMAINS: Dict[str, DomainPack] = {p.name: p for p in (_DEVICES, _MEDICAL)}

_active: ContextVar[Optional[str]] = ContextVar("active_domain", default=None)


class UnknownDomain(ValueError):
    pass


def resolve_name(name: Optional[str]) -> str:
    """Validate a domain name (None → the default from the environment)."""
    name = (name or os.getenv("DOMAIN") or DEFAULT_DOMAIN).strip().lower()
    if name not in DOMAINS:
        raise UnknownDomain(f"Unknown domain '{name}'. Available: {', '.join(sorted(DOMAINS))}")
    return name


def get_domain(name: Optional[str] = None) -> DomainPack:
    """The named pack, or the active one."""
    return DOMAINS[resolve_name(name or _active.get())]


def set_active(name: Optional[str]) -> str:
    """Make `name` active for the current context (one API request). Returns the resolved name."""
    resolved = resolve_name(name)
    _active.set(resolved)
    return resolved


@contextmanager
def use_domain(name: str) -> Iterator[DomainPack]:
    """Run a block of code with `name` as the active domain."""
    token = _active.set(resolve_name(name))
    try:
        yield DOMAINS[_active.get()]
    finally:
        _active.reset(token)


__all__ = [
    "DEFAULT_DOMAIN", "DOMAINS", "DomainPack", "EntityType", "Example", "Prompts",
    "RelationType", "UnknownDomain", "get_domain", "resolve_name", "set_active", "use_domain",
]
