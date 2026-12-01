# Deploying to a public server

`docker-compose.prod.yml` runs the whole app on one Linux server behind
[Caddy](https://caddyserver.com), which gets an HTTPS certificate on its own.
Only ports 80 and 443 are open to the internet; Neo4j, Qdrant and the API are
reachable only from inside Docker.

For free hosting without a server of your own (Render + Neo4j Aura + Qdrant
Cloud), see [DEPLOY_RENDER.md](DEPLOY_RENDER.md).

```
visitor ──HTTPS──▶ Caddy :443 ──▶ nginx (UI + /api paths) ──▶ FastAPI ──▶ Neo4j, Qdrant
                                                                   └──▶ LLM provider (Groq, …)
```

## What a public deployment adds

| Protection | Setting | Default in `docker-compose.prod.yml` |
|---|---|---|
| Uploading and deleting documents need the admin token (`X-Admin-Token`); the Documents page asks for it | `ADMIN_TOKEN` | **required**, the stack will not start without it |
| Questions per visitor, so nobody can use up your LLM quota | `QUERY_LIMIT_PER_MINUTE`, `QUERY_LIMIT_PER_DAY`, `QUERY_LIMIT_GLOBAL_PER_DAY` | 5 per minute, 50 per day, 500 per day for all visitors together |
| Databases and the API not reachable from outside | (no published ports) | only Caddy publishes 80/443 |
| Other websites cannot call the API from a browser | `CORS_ORIGINS` | empty (UI and API share one origin) |
| HTTPS, security headers | `SITE_ADDRESS` | `:80` (plain HTTP) until you set a domain name |

Visitors can ask questions and browse the graph and the library. A valid admin
token also skips the question limits.

## 1. A server

- **8 GB RAM**, 2+ CPU cores, 30 GB disk. The embedding and reranking models need
  about 3 GB of RAM and disk; Neo4j is capped at 1.5 GB (`NEO4J_HEAP`,
  `NEO4J_PAGECACHE`). 4 GB servers run out of memory when the reranker loads.
- Ubuntu 24.04 (any Linux with Docker works). Hetzner, DigitalOcean, Linode and the
  large clouds all have a suitable size; check current prices and free tiers.
- Optional but recommended: a domain name with an **A record** pointing at the
  server's IP address, for HTTPS.

## 2. Install Docker and open the firewall

```bash
curl -fsSL https://get.docker.com | sh          # Docker Engine + Compose plugin
sudo ufw allow OpenSSH && sudo ufw allow 80 && sudo ufw allow 443 && sudo ufw enable
```

Docker publishes ports past `ufw`, which is one reason the production compose
file publishes nothing except Caddy.

## 3. Get the code and configure it

```bash
git clone https://github.com/<you>/<repo>.git graph-rag && cd graph-rag
cp .env.example .env
nano .env
```

Set at least:

```bash
NEO4J_PASSWORD=<a long random password>
GROQ_API_KEY=<your key>                 # or GEMINI_ / OPENAI_API_KEY
ADMIN_TOKEN=<output of: openssl rand -hex 32>
SITE_ADDRESS=your-domain.example        # or leave unset to test on http://<server-ip>
```

Keep `.env` private; it is in `.gitignore` and `.dockerignore`.

## 4. Start it

```bash
docker compose -f docker-compose.prod.yml up -d --build
docker compose -f docker-compose.prod.yml ps        # all services "running" / "healthy"
docker compose -f docker-compose.prod.yml logs -f backend caddy
```

The first build takes several minutes (PyTorch, the frontend build). The models
download on the first question, about 3 GB, and are kept in a volume after that.

Open `https://your-domain.example` (or `http://<server-ip>` with `SITE_ADDRESS`
unset). If the certificate fails, check that the A record points at this server
and that ports 80 and 443 are open: Let's Encrypt needs both.

## 5. Add the documents

The sample PDFs are inside the backend image. Ingest them from the server:

```bash
docker compose -f docker-compose.prod.yml exec backend \
  python run_stage1.py --pdf-dir data/pdfs/devices --domain devices
docker compose -f docker-compose.prod.yml exec backend \
  python run_stage1.py --pdf-dir data/pdfs --domain medical
```

Or upload PDFs from the Documents page after entering the admin token.

**Reuse your local extractions (no LLM calls).** Ingestion caches every chunk's
LLM reply in `.cache/extractions/`, keyed by the model and the prompts. Copy your
local cache to the server before ingesting and the same PDFs are re-extracted for
free, as long as the server uses the same model:

```bash
scp -r .cache/extractions <user>@<server>:~/graph-rag/extractions   # from your computer
docker compose -f docker-compose.prod.yml cp extractions/. backend:/app/.cache/extractions/
```

## Operating it

| Task | Command |
|---|---|
| Update to the latest code | `git pull && docker compose -f docker-compose.prod.yml up -d --build` |
| Logs | `docker compose -f docker-compose.prod.yml logs -f --tail 100 backend` |
| Restart | `docker compose -f docker-compose.prod.yml restart backend` |
| Back up Neo4j | `docker compose -f docker-compose.prod.yml stop neo4j`, then `docker run --rm -v graph-rag_neo4j-data:/data -v "$PWD":/backup neo4j:5.26-community neo4j-admin database dump neo4j --to-path=/backup`, then start it again |
| Change a limit | edit `.env`, then `docker compose -f docker-compose.prod.yml up -d backend` |
| Rotate the admin token | new `ADMIN_TOKEN` in `.env`, `up -d backend`; browsers holding the old one are locked out and asked again |

## Good to know

- **Speed.** On Groq's free tier the app's rate limiter pauses to stay under the
  token-per-minute limit, so an answer can take 1-2 minutes. A paid tier, or a
  higher `GROQ_TPM` matching your account, makes it much faster.
- **One backend process.** The question limits are counted in memory, which is
  exact with the image's single uvicorn worker. They reset when the backend restarts.
- **Graph algorithms (GDS)** are optional: `NEO4J_PLUGINS=["graph-data-science"]` in
  `.env` enables the GDS route. Without it the other retrieval routes are used.
- **The API docs** (`/docs`) stay public; they only describe the endpoints, and the
  ones that change data need the token.
