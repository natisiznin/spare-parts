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
