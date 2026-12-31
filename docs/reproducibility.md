# PlantDesk — Reproducibility and deployment reference

This companion document records setup and configuration for reproducing the experiments. The [portfolio case study](../README.md) describes the problem, architecture, implementation, observed results, and limitations.

## Local development

Python 3.12 is the tested runtime. Use a private environment file and dedicated demo collections.

### 1. Clone and install

```bash
git clone https://github.com/natisiznin/spare-parts.git
cd spare-parts

python -m venv .venv
```

Activate the environment:

```bash
# macOS or Linux
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
pip install -r requirements.txt
```

### 2. Configure Gemini, Jina and Qdrant

Create a private `.env` file at the repository root. Use your own API keys from [Google AI Studio](https://aistudio.google.com/), [Jina AI](https://jina.ai/) and [Qdrant Cloud](https://cloud.qdrant.io/). The Qdrant URL is the cluster **endpoint**, not its cluster ID.

```dotenv
PLANTDESK_PROFILE=community
STORAGE_BACKEND=local
LLM_PROVIDER=gemini
LLM_MODEL_NAME=gemini-3.5-flash-lite
GEMINI_API_KEY=your-gemini-key
JINA_API_KEY=your-jina-key
QDRANT_MODE=cloud
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your-qdrant-key
QDRANT_COLLECTION_NAME=plantdesk_maintenance
QDRANT_NOISY_COLLECTION_NAME=plantdesk_noisy
GUARDRAIL_PROVIDER=llm
GUARDRAIL_FAIL_OPEN_INPUT=false
GUARDRAIL_FAIL_OPEN_OUTPUT=false
AUTO_INGEST=true
LANGSMITH_TRACING=false
MAX_SESSION_QUESTIONS=25
```

These are placeholders. Do not paste real secrets into the README, GitHub commits, or public messages. The repository's `.env.example` follows the alternate GCP setup, so the Community example above is the simpler starting point for reproducing the live app.

### 3. Index the knowledge base

```bash
python ingest.py
```

This fills missing clean and mixed collections. Alternatively:

```bash
python ingest.py --maintenance-only  # App's clean corpus
python ingest.py --noisy-only        # Reliability corpus
```

> **Destructive rebuild:** `python ingest.py --force` recreates the selected collection(s). Only run it against a dedicated disposable project index after verifying the collection names, especially if you share a Qdrant account with other projects.

With `AUTO_INGEST=true`, the app also bootstraps its clean collection if it is missing. It does not automatically create the mixed collection unless the mixed reliability path is used. An existing nonempty collection is reused.

### 4. Start the app

```bash
streamlit run app.py
```

Open `http://localhost:8501`. Ask one of the example questions and expand the evidence panel.

Optional command-line workflows:

```bash
python main.py
python demo_reliability.py
python redteam_test.py
python -m unittest discover -s tests -v
```

The first three commands invoke cloud APIs when configured. The last command is offline.

### 5. Optional embedded Qdrant mode

For a smaller local demo, set `QDRANT_MODE=embedded` and omit the Qdrant endpoint/key. This uses Qdrant's in-memory mode rather than its managed service. Jina embeddings/reranking and an LLM provider still require credentials. Because the index is in memory, ingestion in a separate short-lived process does not persist for a later app process; enable `AUTO_INGEST=true` so that each app process can bootstrap its own corpus.

### 6. Optional evaluation

Configure `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` and the appropriate regional `LANGSMITH_ENDPOINT`, plus the existing app credentials. Then:

```bash
python -m plant_assistant.tracing
python evaluate.py             # 16 clean-corpus QA cases
python evaluate.py --mixed     # 16 mixed-corpus QA cases
python evaluate.py --redteam   # 7 attacks each against baseline and guarded
```

The evaluator creates or verifies the versioned dataset, runs serially, and uploads real experiments to LangSmith. It refuses to reuse a dataset whose examples differ from the local source. These suites generate multiple model and retrieval requests, may consume quota, and should only be invoked intentionally. No live evaluation runs on startup. A shared per-process model rate limiter defaults to 12 requests/minute for Gemini, below the observed 15 RPM free-tier limit. Override `LLM_REQUESTS_PER_MINUTE` to match your provider quota; it is not a distributed quota controller. The owner lab supports retrying selected failed QA questions in a separate experiment, preserving the original results.

**Hosted evaluation lab:** In Streamlit app secrets, set a private random `BENCHMARK_ADMIN_TOKEN` of at least 24 characters (never commit it) along with the LangSmith settings. Open the sidebar's **Owner · evaluation lab**, enter that token and select the trace check, graph inspection, QA or mixed red-team suite. The owner can review experiment links, per-case results and download JSON. A process-wide lock prevents simultaneous runs; the token is not public, and no visitor can launch benchmarks without it. Remove the token from secrets to disable the lab entirely.

**LangGraph Studio:** install the official CLI in your local development environment (`pip install -U "langgraph-cli[inmem]"`), configure `.env`, then run `langgraph dev` from the repository root. `langgraph.json` points at the compiled mixed-corpus reliability agent. Studio can inspect model/tool nodes, messages, conditional edges, and checkpoint state. The raw graph does not include the outer screening/cache wrapper; those are visible in the complete LangSmith turn trace. The owner lab can also export the compiled graph's Mermaid topology without a separate server. Offline tests validate actual LangGraph graph construction with a fake LLM, and the deployed owner lab was verified to return its real graph. The hosted LangSmith Studio page requires an Agent Server; no hosted Agent Server or paid Plus plan was created. The local Studio commands are provided for development, not as a claim that a live Studio session was run.

## Deployment

### A. Streamlit Community Cloud (current live deployment)

**Deployment:** [spare-parts-sar.streamlit.app](https://spare-parts-sar.streamlit.app/)

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) and connect your GitHub account, granting access to the repository if necessary.
2. Create the app using repository `natisiznin/spare-parts`, branch `main` and entry point `app.py`.
3. Select Python 3.12 in the advanced settings.
4. Add the environment values as TOML in **Streamlit Secrets**. Use the Gemini configuration below.
5. Deploy. The initial session connects to the clean Qdrant index and, if missing and auto-ingestion is enabled, builds it using local documents.
6. Keep the app's access settings, provider quotas and spending controls appropriate for your use case. New commits to the deployment branch can be picked up by Streamlit without manually copying files.

Example Community Secrets:

```toml
PLANTDESK_PROFILE = "community"
STORAGE_BACKEND = "local"

LLM_PROVIDER = "gemini"
LLM_MODEL_NAME = "gemini-3.5-flash-lite"
GEMINI_API_KEY = "your-gemini-key"

JINA_API_KEY = "your-jina-key"
QDRANT_MODE = "cloud"
QDRANT_URL = "https://your-cluster.qdrant.io"
QDRANT_API_KEY = "your-qdrant-key"
QDRANT_COLLECTION_NAME = "plantdesk_maintenance"
QDRANT_NOISY_COLLECTION_NAME = "plantdesk_noisy"

GUARDRAIL_PROVIDER = "llm"
GUARDRAIL_FAIL_OPEN_INPUT = "false"
GUARDRAIL_FAIL_OPEN_OUTPUT = "false"
AUTO_INGEST = "true"
MAX_SESSION_QUESTIONS = "25"
LANGSMITH_TRACING = "false"

# Optional tracing
# LANGSMITH_TRACING = "true"
# LANGSMITH_API_KEY = "your-langsmith-key"
# LANGSMITH_PROJECT = "plantdesk"
# LANGSMITH_ENDPOINT = "https://api.smith.langchain.com"
# BENCHMARK_ADMIN_TOKEN = "generate-a-private-random-token-24-or-more-characters"
# JUDGE_PROVIDER = "configured"
```

An additional example is available in [`.streamlit/community-secrets.example.toml`](../.streamlit/community-secrets.example.toml), which illustrates a Groq-primary alternative.

This route does **not** require a billing-enabled Google Cloud project or Vertex AI/Model Armor enrollment. It can use low-cost or available free service quotas, but the external model, embedding, reranking, vector database and observability providers may charge for usage or enforce limits. Streamlit apps may sleep, restart or impose resource limits.

### B. Optional Google Cloud Platform deployment

The GCP architecture is preserved for a managed cloud deployment, with:

- **Cloud Storage:** raw and processed policy data.
- **Vertex AI:** Gemini generation.
- **Model Armor:** input and output sanitization.
- **Artifact Registry and Cloud Build:** container image build and storage.
- **Secret Manager:** API credentials and optional OAuth secrets.
- **Cloud Run Job:** one-off document ingestion.
- **Cloud Run Service:** private Streamlit hosting.
- **IAM service account:** scoped runtime access.

Prerequisites are an active billing-enabled GCP project, permissions to enable APIs and provision the necessary infrastructure, a Qdrant Cloud cluster, and Jina credentials. Optional Groq and LangSmith keys can be provided at the script's prompts.

From Google Cloud Shell:

```bash
git clone https://github.com/natisiznin/spare-parts.git
cd spare-parts
bash scripts/deploy_gcp.sh YOUR_GCP_PROJECT_ID
```

The script asks for explicit confirmation before provisioning. It provisions a dedicated runtime service account, bucket (with public-access prevention), Model Armor template and Docker repository, collects secret values through silent prompts, submits a Cloud Build, runs the ingestion job and deploys an IAM-private Cloud Run service. It sets a minimum of zero service instances and a maximum of one, but that is not a global cloud cost cap.

To access the IAM-private service from Cloud Shell:

```bash
gcloud run services proxy plantdesk --region us-central1 --port 8080
```

Open Cloud Shell's Web Preview at port 8080. For an optional Google-login-protected shared URL, run `bash scripts/enable_oauth.sh YOUR_GCP_PROJECT_ID` and follow the OAuth client instructions. The script sets a required verified-email allow-list before optionally granting network-public invocation. Verify authentication before opening real data or paid access to other users.

The GCP deployment attempt was blocked at API activation because billing was not enabled. These scripts and the architecture are included, but successful GCP provisioning and OAuth have not been verified end to end.

### C. Docker / Docker Compose

With a configured `.env`, the repository also contains a Dockerfile and Compose definitions:

```bash
docker compose run --rm ingest
docker compose up --build
```

The app listens on port 8501 locally. For Vertex AI/GCS, Docker Compose mounts Google Application Default Credentials read-only; obtain them via `gcloud auth application-default login` when using that profile.

The Dockerfile pre-downloads the BM25 model and copies code, data, theme and artwork. The default configured-model evaluator uses runtime dependencies; the optional Groq judge needs evaluation extras. Container builds have not been revalidated after the UI redesign.

## Configuration reference

| Setting | Current/default behavior |
| --- | --- |
| `PLANTDESK_PROFILE` | `community` for the live app; code default is `gcp` |
| `STORAGE_BACKEND` | Local files for community; GCS for GCP |
| `LLM_REQUESTS_PER_MINUTE` | Shared process-wide request pacing: 12 for Gemini by default; 0 disables |
| `LLM_PROVIDER` | `gemini`, `groq` or `vertex_ai`; live uses Gemini |
| `LLM_MODEL_NAME` | Configurable provider model; live uses `gemini-3.5-flash-lite` |
| `FALLBACK_PROVIDER` / `FALLBACK_MODEL_NAME` | Optional alternate model with usable credentials |
| `GEMINI_API_KEY` / `GROQ_API_KEY` | Credentials for the selected API providers |
| `JINA_API_KEY` | Required for dense embeddings and reranking |
| `QDRANT_MODE` | `cloud` or in-memory `embedded` |
| `QDRANT_URL` / `QDRANT_API_KEY` | Required for cloud vector storage |
| `QDRANT_COLLECTION_NAME` | `plantdesk_maintenance` |
| `QDRANT_NOISY_COLLECTION_NAME` | `plantdesk_noisy` |
| `EMBEDDING_MODEL_NAME` | `jina-embeddings-v2-base-en` |
| `RERANKER_MODEL_NAME` | `jina-reranker-v2-base-multilingual` |
| `GUARDRAIL_PROVIDER` | `llm` / `gemini_lite` / `model_armor` / `none` |
| `GUARDRAIL_FAIL_OPEN_INPUT` / `GUARDRAIL_FAIL_OPEN_OUTPUT` | Both `false` by default |
| `GUARDRAIL_HISTORY_TURNS` | 6 recent user turns |
| `SEMANTIC_CACHE_MAX_ENTRIES` | 500 |
| `SEMANTIC_CACHE_TTL_SECONDS` | 3,600 |
| `MAX_SESSION_QUESTIONS` | 25; a session usage limit, not a global rate limiter |
| `AUTO_INGEST` | True by default for community, false for GCP |
| `LANGSMITH_TRACING` | Optional; default false |
| `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` | Observability settings; legacy project or agent address, not both |
| `LANGSMITH_AGENT_ID`, `LANGSMITH_AGENT_ENVIRONMENT` | Agent-address mode; live uses `plantdesk` and `local` |
| `JUDGE_PROVIDER` | `configured` (default, same-model judge) or `groq` (independent model) |
| `JUDGE_MODEL_NAME` | `openai/gpt-oss-120b` for optional Groq judge |
| `BENCHMARK_ADMIN_TOKEN` | Private token of at least 24 characters to enable the owner-only lab |
| `REQUIRE_OAUTH`, `ALLOWED_USER_EMAILS` | Optional application login gate |
| `PROJECT_ID`, `GCS_BUCKET_NAME`, `LOCATION` | Alternate GCP settings |
| `MODEL_ARMOR_LOCATION`, `MODEL_ARMOR_TEMPLATE_ID` | Alternate GCP safety provider |

Chunk size, overlap, candidate count, top-k, category allow-list, relevance threshold and semantic cache similarity threshold are defined in [`config.py`](../plant_assistant/config.py) as code-level constants.

### Troubleshooting

| Symptom | What to check |
| --- | --- |
| Credentials warning | Verify selected profile/provider, secrets names, API key presence and Qdrant endpoint. Use the private Secrets editor or local .env. |
| Cannot initialize knowledge base | Check app logs, Qdrant connection, Jina API quotas and that the selected collection exists or `AUTO_INGEST=true`. |
| Vector size or schema mismatch | Confirm embedding model and hybrid index schema. Build a fresh, dedicated collection for a changed model. |
| Input repeatedly refused | Inspect the screening provider logs and quota; a provider error fails closed and can look like a content refusal. |
| No source panel entries | Cache hits, refusals or contextual answers may not make a new tool call. Inspect LangSmith traces or logs before diagnosing hallucination. |
| Tracing indicator but no runs | Check the exact LangSmith environment setting, API key and project; run the connectivity check. |
| Streamlit reports missing repository | Verify branch/path (`main`, `app.py`) and GitHub access permissions; private source repositories require appropriate authorization. |
| Slow first response | Cold startup can initialize search resources; each normal query may require embeddings, reranking and multiple model calls. Review provider latency and traces. |
| Model Armor / Cloud Run API activation fails | The GCP profile requires billing-enabled project access. Use community mode if GCP is not available. |
