"""
Peak memory of the app with the small-server models (Dockerfile.render).

Loads the API modules, then the three models, and runs them on realistic
input: the work a first question does (peaks while the reranker loads; the
server then settles near 280 MB). Exits 1 above LIMIT_MB. CI runs it in the
Render image with Render's 512 MB memory cap:
    docker run --rm --memory 512m graph-rag-render python deploy/check_light_memory.py
"""

import os
import resource
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIMIT_MB = int(os.getenv("LIMIT_MB", "460"))


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # Linux: KB


import backend.main  # noqa: E402,F401  (the API, as uvicorn loads it)
from ingestion.embedder import embed_query, embed_texts  # noqa: E402
from pipeline.entity_linker import _EmbeddingLinker  # noqa: E402
from pipeline.reranker import _score_candidates  # noqa: E402

print(f"API loaded:            {peak_mb():.0f} MB")
embed_texts(["The drain pump is blocked; clean the filter behind the kick plate. " * 25] * 32,
            show_progress=False)
embed_query("washer will not drain")
print(f"+ embedder (32 chunks): {peak_mb():.0f} MB")
linker = _EmbeddingLinker()
linker.build_index([f"Entity name {i}" for i in range(2000)])
linker.query("won't empty water")
print(f"+ linker (2000 names):  {peak_mb():.0f} MB")
scores = _score_candidates("washer will not drain", ["Clean the drain filter. " * 40] * 24)
assert len(scores) == 24 and all(0 <= s <= 1 for s in scores), scores
peak = peak_mb()
print(f"+ reranker (24 texts):  {peak:.0f} MB  (limit {LIMIT_MB} MB)")
sys.exit(0 if peak <= LIMIT_MB else 1)
