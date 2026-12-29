# PlantDesk — Industrial Maintenance & Spare Parts Assistant

A domain adaptation of the user-provided HR Policy Assistant reference project. It retains the reference's RAG architecture and framework code, with a newly authored fictional maintenance corpus, domain prompts, evaluation set, UI and deployment automation. The supplied archive had no license file: do not redistribute the reference-derived source publicly without checking the upstream licensing/permission.

## What it does

Natural-language answers to work-order, preventive maintenance scheduling, inventory/reorder-point, critical-spares, procurement, receiving, asset registry, reliability, shutdown planning, and contractor coordination questions, with retrieved document citations. The handbook is fictitious; it is not an approved industrial operating or safety manual.

```mermaid
flowchart LR
    A[TXT / PDF / DOCX / PPTX] --> B[GCS raw]
    B --> C[GCS processed JSON]
    C --> D[Chunking + Jina embeddings]
    D --> E[Qdrant dense + BM25]
    Q[Streamlit chat] --> F[Model Armor input]
    F --> G[LangGraph agent / scoped search]
    E --> G
    G --> H[Jina reranker]
    H --> I[Vertex AI Gemini / Groq fallback]
    I --> J[Model Armor output]
    J --> Q
```

- **Cloud:** Google Cloud Storage, Vertex AI, Model Armor, Artifact Registry, Cloud Run, Secret Manager
- **Retrieval:** LangChain, Qdrant dense + sparse hybrid search and metadata filtering, Jina embeddings and reranking
- **Agent:** LangGraph conversation memory, session-scoped semantic cache, LiteLLM routing
- **Quality:** LangSmith evaluation (optional), adversarial suite and unit tests
- **Interface:** Streamlit, optional Google OAuth email allowlist

## Deploy from Cloud Shell

1. Clone the private repo in Cloud Shell (GitHub CLI may request login).
2. In the repo folder run:

```bash
bash scripts/deploy_gcp.sh YOUR_GCP_PROJECT_ID
```

The script enables APIs, creates a dedicated service account, bucket, Model Armor template and Artifact Registry, accepts credentials through silent prompts, builds the image, executes an ingestion job, and deploys an IAM-private Cloud Run service. Min instances is zero; max instances is one. Cloud services/model calls can still incur costs; review billing and quotas before running. The script reuses existing Secret Manager entries.

Required: Qdrant cluster URL and key, Jina API key, billing-enabled GCP project, authorization to enable services and manage IAM. Optional: Groq API key for failover and LangSmith for evaluation.

To use the private service, run `gcloud run services proxy plantdesk --region us-central1 --port 8080` and use Web Preview port 8080. To share via a Google-login protected URL, run `bash scripts/enable_oauth.sh YOUR_GCP_PROJECT_ID` and follow the printed Auth Platform client instructions. Do not grant public Cloud Run invocations without the OAuth gate.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
gcloud auth application-default login
python ingest.py
streamlit run app.py
```

Fill the required environment variables in your private .env file. Use a fresh Qdrant collection for the PlantDesk corpus. `python ingest.py --force` recreates the selected collection; only use it for disposable project collections. The app never automatically writes to GCS or indexes on startup unless AUTO_INGEST is explicitly enabled.

`python -m unittest discover -s tests` runs offline domain tests; `python main.py`, `python demo_reliability.py`, `python redteam_test.py` and `python evaluate.py` require configured cloud services. No live evaluation scores are claimed until these actually run. Install the optional evaluation dependencies with `pip install -r requirements-eval.txt`. The optional eval uses separate Groq judge calls, which can cost money. Guardrails and prompt grounding reduce risk but cannot guarantee factual accuracy or safe operation.

## Low-cost Community Cloud deployment (no GCP billing account)

The **community profile** preserves the same LangChain/LangGraph agent, metadata-scoped hybrid Qdrant retrieval, Jina embeddings and reranking, conversation memory, semantic cache, adversarial tests and LangSmith evaluation. It changes only infrastructure: the Git-versioned documents replace GCS, Groq is the main model provider through LiteLLM, and an LLM classifier supplies input/output screening instead of Model Armor. The original GCP profile and scripts remain supported.

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub. Authorize access to your private repository if needed.
2. Create an app from repository `natisiznin/spare-parts`, branch `main`, entry point `app.py`. Select Python 3.12 in Advanced settings.
3. Paste the example in [community-secrets.example.toml](.streamlit/community-secrets.example.toml) into Secrets and replace the credential placeholders with your own keys.
4. Deploy. On the first successful session PlantDesk creates the clean Qdrant index directly from `data/`; later sessions reuse it. The noisy evaluation collection can be created separately via `python ingest.py`.

Do not publish a public app with unrestricted paid API access. Start with a private Streamlit app and set provider usage limits where available. The per-session cap is not a global billing limit. Free service tiers have quota, dormancy, and resource limits. An optional Gemini Developer API key enables a genuine second provider; otherwise the router falls back to a second Groq model when available.

If Qdrant Cloud signup is blocked, set `QDRANT_MODE = "embedded"` and remove the two Qdrant credentials. The identical Qdrant hybrid API then operates in the app process, with the small corpus recreated after a restart. This is a lower-infrastructure demo option, not a managed vector database and not persistent across restarts.

The lower-cost LLM classifier is **not** Google Model Armor and is not a production security or industrial safety guarantee. Document category filters and reranking relevance gates remain active. The sample policies are entirely fictional.
