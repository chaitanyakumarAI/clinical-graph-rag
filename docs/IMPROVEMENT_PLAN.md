# Improvement Plan

Survey of every part of the project, with what to improve in each part and how.
Rule for every item: **same tech stack** (FastAPI, Neo4j + GDS, Qdrant,
sentence-transformers, OpenAI-compatible LLM client, React + Vite + Cytoscape +
Recharts). No new frameworks or databases.

Priority: **P1** = do now, **P2** = do if time allows, **P3** = noted only.
✅ = done (each one is a commit on the `improvements` branch; see README → Changes in this fork).

---

## 0. The main change: make the domain a configuration, not code

### What the survey found

The medical domain is copied by hand into at least 12 places. The entity and
relation lists alone appear in five:

| Where | What is hard-coded |
|---|---|
| `ingestion/entity_extractor.py` | `VALID_ENTITY_TYPES`, `VALID_RELATION_TYPES`, the extraction prompt with its relation glossary and a metformin example |
| `ingestion/ontology_validator.py` | `ALL_ENTITY_TYPES` and `ONTOLOGY` (domain/range of every predicate) |
| `graph/neo4j_client.py` | `NODE_LABELS`, `RELATION_TYPES`, and UMLS/MeSH/RxNorm indexes on Drug/Disease/Gene |
| `pipeline/query_planner.py` | route examples, keyword→relation table, a third copy of the relation list in `_validate_relations` |
| `pipeline/query_rewriter.py` | "medical question", medical abbreviation list, a diabetes example |
| `pipeline/entity_extractor_lite.py` | "biomedical entity spotter", type list, examples |
| `pipeline/cypher_generator.py` | "biomedical knowledge graph", Drug→TREATS→Disease example |
| `pipeline/generator.py`, `pipeline/completeness.py` | "medical assistant", "clinical" tone |
| `ingestion/deduplicator.py` | medical abbreviation map (`t2dm`, `ckd`, `copd`, …) |
| `backend/main.py`, `vector/qdrant_client.py`, `graph/graph_loader.py` | API title, `medical_chunks` collection name |
| `frontend/src/entityTypes.js`, `QueryPanel.jsx`, `App.jsx`, `index.html` | type colours/shapes, example questions, page title and copy |
| `ingestion/identifier_linker.py`, `enrichment/primekg_*`, `run_stage2.py` | UMLS / MeSH / RxNorm lookups and PrimeKG import (medical-only by nature) |

Because of this, changing domain today means editing every one of these files and
keeping them in sync by eye. A mismatch fails silently (for example, a relation in
the prompt but not in the planner's allow-list is dropped without a message).

### The fix: one "domain pack" per domain

```
domains/
  __init__.py        load_domain() → reads DOMAIN env (default set in .env)
  base.py            DomainPack dataclass (the contract)
  medical.py         today's schema, prompts and examples, moved here unchanged
  <new_domain>.py    the new domain
```

A `DomainPack` holds:

* `name`, `title`, `assistant_role` ("a precise medical assistant" …), `tone`
* `entity_types` — name, group, description, UI slot (colour) and Cytoscape shape
* `relation_types` — name, description, `domain` and `range` (feeds the ontology)
* `abbreviations` — for the deduplicator and the rewriter prompt
* `examples` — extraction example (input text → JSON), planner route examples,
  keyword→relation hints, rewriter example, UI example questions
* `id_linker` / `enrichment` — optional hooks; medical keeps UMLS + PrimeKG,
  other domains leave them empty
* `collection` — Qdrant collection name, so two domains never share vectors

Every file in the table reads from the pack instead of its own copy. The prompts
become templates filled from the pack. A new `GET /domain` endpoint returns the
UI-facing part (types, colours, shapes, examples, title) so the frontend has no
domain knowledge of its own.

Result: switching domain = set `DOMAIN=<name>` and re-ingest. The architecture,
routes, retrieval, GDS, reranker, evaluation and UI stay exactly as they are.

Tests to add: every relation's domain/range types exist; every prompt mentions
every type; planner allow-list == pack relations; `/domain` shape; extraction cache
fingerprint changes when the domain changes (it already hashes prompts + types).

### Decision

* **New default domain: device troubleshooting** (product manuals → problem /
  error code → cause → fix, with parts, tools and safety warnings). See §12.
* **Medical stays as a second pack**, switchable at runtime: the UI sends an
  `X-Domain` header with every request; `DOMAIN` in `.env` sets the default.
* How the two domains share one Neo4j and one Qdrant without mixing:
  * Qdrant: one collection per pack (`device_chunks`, `medical_chunks` — the
    existing medical vectors stay where they are).
  * Neo4j: packs use **disjoint entity labels** (enforced by a test). Every
    seed lookup, traversal, GDS projection, stats count and explore query is
    filtered to the active pack's labels; `Document` nodes carry a `domain`
    property (old documents without one count as medical).
  * Per-request selection uses a `ContextVar`, so two users on different
    domains at the same time never see each other's schema or prompts.
* The medical prompts, types and ontology were moved verbatim (checked by
  hashing them before and after), so the existing extraction cache still hits.

---

## 1. Ingestion (`ingestion/`)

| # | Finding | Improvement | P |
|---|---|---|---|
| 1.1 | Prompt, types and examples hard-coded (see §0) | Build from the domain pack | P1 ✅ |
| 1.2 | Relations with an ontology direction error are dropped (`_is_type_consistent`) even though the validator already knows the fix | Swap subject/object when `suggested_predicate` is set; merge a swap that duplicates a triple, keeping the higher confidence | P1 ✅ |
| 1.2b | The cache stored results *after* validation, so any validation change needed new LLM calls to take effect | Cache the raw LLM reply and validate on load. Old cache files have the same shape and still load (checked: all 12 medical chunks hit) | P1 ✅ |
| 1.3 | Relation endpoints skip the grounding check: `upsert_relation` MERGEs both nodes, so a relation can bring back a node the entity filter dropped | **Measured, not adopted.** On the medical cache it would drop 12 of 173 relations, nearly all true facts stated through a pronoun ("It also treats heart failure") or in other words ("pregnant patients" for "pregnancy"). A document-level check (endpoint must be an entity somewhere in the same document) is the better rule | P2 |
| 1.4 | Chunker splits on character count, so sentences are cut mid-word | Snap the window end back to the nearest sentence/paragraph break. Changes every chunk's text, so every cached extraction would miss on re-ingest; do it together with the next planned re-ingest | P2 |
| 1.5 | `pdf_parser` keeps headers/footers and page numbers repeated on every page | Drop lines that repeat on ≥ 60 % of pages | P2 |
| 1.6 | Abbreviation map in `deduplicator.py` is medical | Move to the pack | P1 ✅ |
| 1.6b | **Bug:** the deduplicator fuzzy-merged any two names scoring ≥ 90, whatever their type. A one-digit difference scores that high: "AquaWash 7"/"AquaWash 8" 90 (the sample washer manual names both), "Type 1 Diabetes"/"Type 2 Diabetes" 93, "Stage 3 …"/"Stage 4 Chronic Kidney Disease" 97 | Fuzzy-merge only names of the same type whose numbers are identical | P1 ✅ |
| 1.6c | `normalize_name` title-cases every word, which mangles product names: "AquaWash" → "Aquawash", "USB-C" → "Usb-c", "eGFR" → "Egfr" | Capitalise only all-lowercase words. Renames some existing medical nodes, so pair it with the next re-ingest | P2 |
| 1.7 | Extraction runs chunks strictly one by one | Keep sequential for free tier; optional `EXTRACTION_CONCURRENCY` for paid keys (the rate limiter already exists) | P3 |

## 2. Graph store (`graph/`)

| # | Finding | Improvement | P |
|---|---|---|---|
| 2.1 | `NODE_LABELS` / `RELATION_TYPES` duplicated | Read from the pack | P1 ✅ |
| 2.2 | UMLS/MeSH/RxNorm indexes created for every domain | Only create ID indexes the pack declares | P1 ✅ |
| 2.3 | `get_source_map` scans every Document→Chunk pair on every query | Cache it and invalidate on ingest/delete (same pattern as the entity-linker cache) | P1 ✅ |
| 2.4 | GDS uses one projection name `rag_live` for every request; two concurrent queries can drop each other's projection | Unique projection name per request (uuid suffix), always dropped in `finally` | P1 ✅ |
| 2.5 | No uniqueness constraint on `Document.sha256` / `Chunk.chunk_id` (only indexes) | Use constraints so a double upload cannot create duplicates | P2 |

## 3. Vector store (`vector/`)

| # | Finding | Improvement | P |
|---|---|---|---|
| 3.1 | Collection name `medical_chunks` | From the pack (`QDRANT_COLLECTION` still overrides) | P1 ✅ |
| 3.2 | Search returns every chunk regardless of document | Optional `source` filter, so the UI's document filter also limits retrieval | P2 |

## 4. Query pipeline (`pipeline/`)

| # | Finding | Improvement | P |
|---|---|---|---|
| 4.0 | **Bug:** intent-aware retrieval only follows edges *out of* the seed and filters the label of the far end. "What drugs treat type 2 diabetes?" seeds on the disease, but `TREATS` points *into* it, so nothing matches — and an empty result returns no graph context at all instead of falling back to the induced subgraph | Match the relation in either direction, filter the label of the *other* node, keep the edge's real direction, fall back to the induced subgraph when empty | P1 ✅ |
| 4.0b | GDS projects `"*"`, so PageRank and similarity run over Chunk / Document / Evidence nodes too (text chunks rank as "influential entities"); the Cypher shortest-path fallback walks through Chunk nodes | Project only the domain's entity labels and relation types; restrict the fallback path to entity nodes (done with the domain switch) | P1 ✅ |
| 4.1 | All prompts say "medical" and use medical examples | Each pack has its own prompts | P1 ✅ |
| 4.2 | Planner's relation allow-list is a third copy | Use the pack | P1 ✅ |
| 4.3 | Entity linker tier 2 uses `partial_ratio`, so short names ("AF", "ACE") match any longer name containing them | Use `token_sort_ratio` for names ≤ 4 chars and keep `partial_ratio` for longer ones; add tests | P1 ✅ |
| 4.4 | `EMBED_MODEL` defaults differ: BGE in `embedder.py`, MiniLM in `entity_linker.py`; setting the variable changes both | Separate `LINKER_EMBED_MODEL` variable | P2 |
| 4.5 | Reranker scores triples written as `A --[TREATS]--> B` with a cross-encoder trained on sentences | Verbalise triples ("Metformin treats type 2 diabetes") using the pack's relation descriptions before scoring | P1 ✅ |
| 4.6 | Reranker mixes Qdrant cosine and graph confidence on one 0.4 weight | Min-max normalise each source's first-stage score before fusing | P2 |
| 4.7 | Spotting, planning and rewriting are three sequential LLM calls | Run spotting and planning in parallel threads (both only need the chunks) — lower latency, same quota | P2 |
| 4.8 | Completeness check always costs an extra call on multi-part questions | Make it a request option, default on only for `hybrid_multi` (already partly the case) | P3 |

## 5. LLM layer (`llm/`)

| # | Finding | Improvement | P |
|---|---|---|---|
| 5.1 | No record of token use per query | Return `usage` (calls, tokens, model) in the `/query` response and show it in the Details panel | P2 |
| 5.2 | Rate limiter is per process | Fine for one worker; document it | P3 |

## 6. Backend API (`backend/main.py`)

| # | Finding | Improvement | P |
|---|---|---|---|
| 6.1 | `query()` is ~250 lines in one function | Split into `_retrieve`, `_graph_context`, `_answer`, `_provenance` helpers (no behaviour change, covered by existing API tests) | P2 |
| 6.2 | No `/domain` endpoint | Add (see §0) | P1 ✅ |
| 6.3 | `/ingest` has no upload size or type check | Reject non-PDF and files over `MAX_UPLOAD_MB` with 413/415 | P1 ✅ |
| 6.4 ✅ | `allow_origins=["*"]` and unauthenticated delete/purge | `CORS_ORIGINS` env (default localhost:5173/8080); `ADMIN_TOKEN` (`X-Admin-Token`) on ingest, delete and purge; per-visitor question limits; `docker-compose.prod.yml` + Caddy, `docs/DEPLOY.md` | P2 → done (needed to deploy) |
| 6.5 | Misplaced comment about `/ingest` threads above `_merge_round_robin` | Move it | P3 |

## 7. Frontend (`frontend/src/`)

| # | Finding | Improvement | P |
|---|---|---|---|
| 7.1 | `entityTypes.js` and example questions are medical | Load from `GET /domain`; keep the colour-blind-checked palette and shape logic | P1 ✅ |
| 7.2 | Title, favicon text, hero copy say "Clinical" | From the pack (`title`, `tagline`) | P1 ✅ |
| 7.3 | No query history | Keep the last 10 questions in `localStorage` (try/catch), shown under the composer | P2 |
| 7.4 | Answer cannot be exported | "Copy as Markdown" with citations | P3 |

## 8. Evaluation (`evaluation/`)

| # | Finding | Improvement | P |
|---|---|---|---|
| 8.1 | `testset.json` is medical | One test set per domain: `evaluation/testsets/<domain>.json`; runner takes `--domain` | P1 ✅ |
| 8.2 | A full RAGAS run uses a lot of quota | Keep `--subset`; add `--dry-run` that prints how many LLM calls a run would make | P2 |

## 9. Tests and CI

| # | Finding | Improvement | P |
|---|---|---|---|
| 9.1 | Tests import medical types directly | Parametrise the schema tests over every domain pack | P1 ✅ |
| 9.2 | No tests for the chunker, ontology validator or deduplicator | Add small unit tests (writing them found 1.6b) | P1 ✅ |
| 9.3 | No frontend tests | Out of scope (would add a test framework = new stack); lint + build stay the frontend check | P3 |

## 10. Packaging and ops

| # | Finding | Improvement | P |
|---|---|---|---|
| 10.1 | `requirements.txt` has only `>=` bounds, builds not reproducible | Add upper bounds on the major version (`fastapi>=0.111,<1`) — same packages | P2 |
| 10.2 | `docker-compose.yml` has no `DOMAIN` | Nothing to change: the backend service already loads `env_file: .env`, so `DOMAIN` reaches it | P1 ✅ |
| 10.3 | `test_connection.py`, `test_get_source_map.py` at the root look like tests but need live services | Move to `scripts/` (ask first: this moves files) | P3 |

## 11. Documentation

* README: new domain, how to switch domain, how to add a domain pack.
* `docs/ARCHITECTURE_NOTES.md`: §0 design, updated file references, §11 rows.
* `docs/ADDING_A_DOMAIN.md`: step-by-step guide (copy a pack, fill types, add sample PDFs and a test set).

---

## 12. Choosing the new domain

The pipeline is built for **documents full of named things linked by typed
relations, where good questions need 2+ hops**. These domains fit with small changes:

| Domain | Entity types (≈ medical counterpart) | Multi-hop question example | Optional ID linker / enrichment (≈ UMLS / PrimeKG) |
|---|---|---|---|
| **Cybersecurity threat intelligence** | ThreatActor, Malware, Vulnerability (≈Disease), Technique, Tool, Software, Indicator (≈Symptom), Mitigation (≈Drug), Impact (≈SideEffect), Sector (≈PatientGroup), Framework (≈Guideline) | "Which mitigations cover the techniques used by the actor that exploits CVE-2023-34362?" | CVE / CWE IDs; MITRE ATT&CK STIX bundle (public JSON) |
| Legal and regulatory compliance | Regulation, Article, Obligation, Organization, Penalty, Jurisdiction, Right, Authority | "Which obligations in GDPR apply to processors and what penalties follow a breach?" | CELEX / ELI identifiers |
| Finance (company filings) | Company, Person, Product, Subsidiary, Risk, Metric, Market, Regulator | "Which suppliers of company X face the same regulatory risk as X?" | Ticker / LEI / CIK |
| Agriculture and plant health | Crop, Pest, PlantDisease, Pesticide, Symptom, Region, Practice | "Which pesticides treat pests that also spread disease Y in wheat?" | EPPO codes |

A second round looked for **easy topics that many people would use**: device
troubleshooting from product manuals, cooking and nutrition, travel guides, and
courses and careers.

**Chosen: device troubleshooting.** Everyone owns devices and has their manuals
as PDFs, and the reasoning has the same shape as clinical reasoning:

| Medical | Devices |
|---|---|
| Symptom | Problem, ErrorCode |
| Disease | Cause |
| Treatment / Drug | Fix / Part |
| Contraindication | SafetyWarning |
| Organ | Component |
| PatientGroup | Device |
| `HAS_SYMPTOM`, `TREATS`, `CAUSES` | `PRODUCES` / `INDICATES`, `RESOLVES`, `LEADS_TO` |

Example question: "My washer shows E21 and won't drain: why, and how do I fix it?"
(error code → cause → fix, plus the safety warning on the fix, i.e. a 2-3 hop question).

## 13. Order of work

1. Domain pack contract + medical pack (pure refactor; all existing tests must pass unchanged).
2. Wire every backend file to the pack; add schema tests.
3. `/domain` endpoint; frontend reads it.
4. New domain pack, synthetic sample PDFs, test set.
5. P1 fixes from §1–§10, one commit each.
6. Docs.
7. Ingest the new sample PDFs and run a small RAGAS subset (**asks first: uses LLM quota**).
