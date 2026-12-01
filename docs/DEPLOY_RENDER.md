# Deploying to Render (free)

The whole app runs as **one Render web service**: the API serves the UI too, so there
is one address and nothing to wire together. The databases are free hosted services.

```
visitor ──HTTPS──▶ Render web service (Dockerfile.render: UI + API, 512 MB)
                        ├──▶ Neo4j Aura Free     (knowledge graph)
                        ├──▶ Qdrant Cloud free   (chunk vectors)
                        └──▶ Groq                (LLM)
```

Everything here has a free plan. For a server you run yourself, see
[DEPLOY.md](DEPLOY.md) (Docker Compose + Caddy) instead.

**Why not Vercel?** Vercel runs Python as short serverless functions with a size
limit. This backend keeps embedding and reranking models in memory and an answer can
take a minute or two on Groq's free tier, so it needs a long-running server. Vercel
can still host the UI if you prefer: see [the last section](#optional-the-ui-on-vercel).

## What is different on a 512 MB server

The normal setup uses PyTorch and models that need about 3 GB of memory.
`Dockerfile.render` runs smaller models on ONNX Runtime (`MODEL_BACKEND=fastembed`,
no PyTorch):

| Job | Normal setup | Render setup |
|---|---|---|
| Chunk embeddings | `BAAI/bge-base-en-v1.5` (768-dim) | `BAAI/bge-small-en-v1.5` (384-dim) |
| Entity linking by meaning | `all-MiniLM-L6-v2`, threshold 0.78 | the same bge-small model, threshold 0.80 |
| Reranking | `BAAI/bge-reranker-v2-m3` (2.3 GB) | `Xenova/ms-marco-MiniLM-L-6-v2` (90 MB) |

Measured with the sample documents: about 150 MB when idle, a peak of about 440 MB
while the models load on the first question, about 280 MB after it. CI checks the
image stays under 512 MB. Answers are a little less precise than with the large
reranker, which also understands languages other than English.

The models are built into the image, so a cold start does not download them.

## 1. Neo4j Aura Free

1. Sign up at [console.neo4j.io](https://console.neo4j.io) and create a **Free** instance.
2. Download the credentials file when it is offered (the password is shown only
   once). It has `NEO4J_URI` (`neo4j+s://….databases.neo4j.io`), `NEO4J_USERNAME`
   and `NEO4J_PASSWORD`.

The free plan holds 200,000 nodes and 400,000 relationships; both sample domains
together use about 700 nodes and 1,500 relationships. The graph algorithms (GDS) are
not available on Aura Free; the app uses its other retrieval routes, as it does
locally without the plugin.

## 2. Qdrant Cloud free cluster

1. Sign up at [cloud.qdrant.io](https://cloud.qdrant.io) and create a **free** cluster.
2. Copy the cluster URL (`https://….cloud.qdrant.io:6333`) and create an **API key**
   for it (shown once).

## 3. Load the documents from your computer

Do this from your own computer rather than on Render: it is faster, and the
extraction cache in `.cache/extractions/` already holds the LLM's answer for every
chunk of the sample PDFs, so **no new LLM calls are made** as long as you use the
same provider and model as before.

```bash
pip install fastembed                      # the Render models, in your venv
cp .env.render.example .env.render         # never committed (.gitignore)
# fill in the Aura and Qdrant values from steps 1 and 2, and your GROQ_API_KEY

python run_stage1.py --pdf-dir data/pdfs/devices --domain devices --env-file .env.render
python run_stage1.py --pdf-dir data/pdfs         --domain medical --env-file .env.render
```

Each command took under a minute in testing. `--env-file` sends everything to the
cloud databases and embeds with the same small model the server uses (the model
settings in `.env.render.example` must match `Dockerfile.render`). Running a command
twice is safe: PDFs already in the graph are skipped.

## 4. Create the service on Render

`render.yaml` describes the service. Render deploys the `main` branch of your GitHub
repository, so push the code there first.

1. Sign up at [render.com](https://render.com) with your GitHub account.
2. **New → Blueprint**, pick this repository. Render reads `render.yaml`.
3. Fill in the values it asks for:

   | Key | Value |
   |---|---|
   | `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` | from the Aura credentials file |
   | `QDRANT_URL`, `QDRANT_API_KEY` | from step 2 |
   | `GROQ_API_KEY` | your Groq key |

   `ADMIN_TOKEN` is generated for you; the question limits are already set.
4. **Apply**. The first build takes several minutes (it builds the UI, installs the
   Python packages and downloads the models).
5. Open the address Render shows (`https://graph-rag-….onrender.com`). `/health`
   should say `"neo4j": "Connection OK"`.

**Admin token.** Uploading and deleting documents need it. Find it under the service's
**Environment** tab and enter it on the Documents page. Visitors can ask questions and
browse the graph without it.

**Updates.** Every push to `main` deploys again (`autoDeployTrigger: commit`).

## What to expect on the free plans

| Service | Limit | What it means |
|---|---|---|
| Render free | Sleeps after 15 idle minutes; about a minute to wake | The first visit after a quiet spell waits. The Starter plan (`0.5c-512mb` in `render.yaml`) does not sleep |
| Render free | 750 instance hours a month per workspace | Enough for one service running all month |
| Render free | Local disk is wiped on restart | Fine: the data lives in Aura and Qdrant. PDFs uploaded through the UI are extracted again if uploaded again |
| Aura Free | Paused after 3 days without use; deleted after 30 days paused | Before showing the demo, open the Aura console and **Resume** if it is paused |
| Qdrant free | Suspended after a week without use; deleted after 4 weeks | Same: open it now and then, or reactivate it in the Qdrant console |
| Groq free tier | Tokens per minute | An answer takes 1–2 minutes because the app paces its calls |

The question limits (5 a minute and 50 a day per visitor, 500 a day for everyone)
keep strangers from using up your Groq quota.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `/health` says `degraded` / `503` naming Neo4j | Aura instance paused: resume it in the console. Or a typo in `NEO4J_URI` / user / password |
| `503` naming Qdrant | Cluster suspended, or wrong `QDRANT_URL` / `QDRANT_API_KEY` |
| "collection holds 768-dim vectors but … 384-dim" | The documents were loaded with the normal models. Load them with `--env-file .env.render` (model settings as in the example), into a new cluster or after deleting the collection |
| Render shows "Out of memory" and restarts | Set `RERANKER_MODEL=none` in the Environment tab (no reranking, about 100 MB less), or move to a plan with more memory |
| Answers take minutes | Groq free-tier pacing; a paid tier or a higher `GROQ_TPM` is faster |
| Upload of a large PDF fails | Load large PDFs from your computer (step 3) instead |

## Optional: the UI on Vercel

The Render service already serves the UI. If you would rather host the UI on Vercel
(it loads instantly even while the Render service is asleep):

1. On Vercel: **Add New → Project**, import this repository, set **Root Directory** to
   `frontend`, and add the environment variable
   `VITE_API_URL=https://<your-service>.onrender.com`. Deploy.
2. On Render, set `CORS_ORIGINS=https://<your-project>.vercel.app` (Environment tab)
   so the browser may call the API from that address.
