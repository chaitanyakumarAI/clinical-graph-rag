# Adding a domain

A domain is one Python file in `domains/` that fills in a `DomainPack`
(`domains/base.py`). The pipeline, graph, vector store and UI read everything
domain-specific from it, so a new subject area needs **no other code change**.

`domains/devices.py` is the easiest one to copy.

## 1. Write the pack

```python
# domains/recipes.py
from domains.base import DomainPack, EntityType, Example, Prompts, RelationType

ENTITY_TYPES = (
    #          name          group      description (for the legend)  colour slot  shape
    EntityType("Recipe",     "Cooking", "A dish with steps",           1, "ellipse"),
    EntityType("Ingredient", "Cooking", "Something a recipe uses",     2, "triangle"),
    EntityType("Allergen",   "Health",  "An allergen an ingredient contains", 3, "diamond"),
    ...
)

RELATION_TYPES = (
    #            name         description             domain (subjects)        range (objects)            verb
    RelationType("USES",     "Recipe uses Ingredient", frozenset({"Recipe"}), frozenset({"Ingredient"}), "uses"),
    RelationType("CONTAINS", "Ingredient contains Allergen", ...),
    RelationType("RELATED_TO", "General relation", frozenset(), frozenset(), "is related to"),
)

PACK = DomainPack(
    name="recipes", title="RecipeGraph", tagline="...", subject="cooking",
    entity_types=ENTITY_TYPES, relation_types=RELATION_TYPES,
    prompts=Prompts(...), collection="recipe_chunks",
    abbreviations={"tbsp": "Tablespoon"}, examples=(Example("...", "kind", "icon"), ...),
)
```

Rules (each is checked by `tests/test_domains.py`, which runs over every pack):

| Rule | Why |
|---|---|
| **Entity labels must not be used by another pack** | All domains share one Neo4j database. Every query is limited to the active pack's labels, which is what keeps the graphs apart. Relation types may repeat. |
| Every relation's domain and range use only the pack's own entity types | They become the ontology the extractor validates triples with |
| Keep a `RELATED_TO` relation | The extractor maps unknown predicates to it |
| The extraction prompt names every entity and relation type; the planner prompt lists every relation type | The planner's output is filtered to the pack's relations; a type the prompt never mentions is never used |
| Colour slots 1–8 are used at most once (0 = neutral "other") | The 8 colours are a colour-blind-checked set; a colour must mean one type. Every type also gets a Cytoscape shape, so colour is never the only cue |
| Its own `collection` name | Each domain has its own Qdrant collection |

Prompt templates and their placeholders:

| Prompt | Placeholders | Used by |
|---|---|---|
| `extraction_system` / `extraction_user` | `{text}` (double other braces: `{{"entities": []}}`) | `ingestion/entity_extractor.py` |
| `spotter_system` | — | `pipeline/entity_extractor_lite.py` |
| `planner_system` | — (must return the same JSON keys and the 4 routes) | `pipeline/query_planner.py` |
| `rewriter_system` | — | `pipeline/query_rewriter.py` |
| `cypher_system` / `cypher_user` | `{schema_text}` `{confidence_min}` `{max_hops}` / `{question}` `{entities_text}` `{route}` | `pipeline/cypher_generator.py` |
| `generator_system` | — | `pipeline/generator.py` |
| `completeness_system` | — | `pipeline/completeness.py` |

Copy the JSON output formats exactly from an existing pack; only the wording and
examples should change.

## 2. Register it

Add it to `DOMAINS` in `domains/__init__.py`:

```python
from domains.recipes import PACK as _RECIPES
DOMAINS = {p.name: p for p in (_DEVICES, _MEDICAL, _RECIPES)}
```

The UI's domain switcher lists it automatically (it reads `GET /domains`). To give it
an icon in the switcher, add it to `DOMAIN_ICON` in `frontend/src/App.jsx`.

## 3. Sample documents and a test set

- PDFs in `data/pdfs/<name>/`, with a `TEST_QUESTIONS.md` listing questions and the
  expected answers. Include a few facts that only make sense across two documents, so
  multi-hop retrieval is actually tested.
- `evaluation/testset_<name>.json` (same format as `testset_devices.json`), and add it
  to `TESTSETS` in `evaluation/run_ragas.py`.

## 4. Ingest and try it

```bash
pytest -q                                          # the pack passes the consistency tests
python run_stage1.py --pdf-dir data/pdfs/<name> --domain <name>
```

Then pick the domain in the UI, or call the API with `X-Domain: <name>`.

Ingestion makes one LLM call per chunk; results are cached per chunk in
`.cache/extractions/`, keyed by the model and the pack's prompts, types and ontology,
so changing the pack re-extracts and an interrupted run resumes for free.
