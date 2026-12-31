# PlantDesk — Industrial Maintenance & Spare Parts Knowledge Assistant

**An agentic retrieval-augmented generation (RAG) application for maintenance planning, spare-parts inventory and industrial policy knowledge.**

[![Live application](https://img.shields.io/badge/Live%20application-PlantDesk-DFAD70)](https://spare-parts-sar.streamlit.app/) [![Python](https://img.shields.io/badge/Python-3.12-3776AB)](https://www.python.org/) [![RAG](https://img.shields.io/badge/Architecture-Agentic%20RAG-657B60)](#system-architecture)

[**Open the live application →**](https://spare-parts-sar.streamlit.app/) · [**Explore the architecture**](#system-architecture) · [**Run locally**](#local-development)

<img src="assets/plantdesk-engraving.webp" alt="Original decorative copperplate illustration of an exploded centrifugal pump, used in the PlantDesk workbench" width="760">

*PlantDesk's visual identity draws on vintage engineering archives and industrial technical engravings. The illustration is decorative, not an equipment assembly or operating diagram.*

> **Scope and disclaimer:** PlantDesk uses a fictional training handbook. It is a portfolio demonstration of knowledge retrieval and administrative maintenance decision support, not a real plant's SOP system, a CMMS/ERP integration, a spare-parts forecasting model, or an authorized safety or maintenance procedure. The assistant does not operate equipment, approve purchases, create work orders, or replace qualified engineering personnel.

## Table of contents

- [Problem statement](#problem-statement)
- [Project overview](#project-overview)
- [Technology stack](#technology-stack)
- [System architecture](#system-architecture)
- [Knowledge base and noise dataset](#knowledge-base-and-noise-dataset)
- [Document ingestion and indexing](#document-ingestion-and-indexing)
- [Hybrid retrieval and reranking](#hybrid-retrieval-and-reranking)
- [Agent and model routing](#agent-and-model-routing)
- [Guardrails and reliability](#guardrails-and-reliability)
- [Conversation memory and semantic caching](#conversation-memory-and-semantic-caching)
- [User interface](#user-interface)
- [Observability and evaluation](#observability-and-evaluation)
- [Testing and verified results](#testing-and-verified-results)
- [Repository structure](#repository-structure)
- [Local development](#local-development)
- [Deployment](#deployment)
- [Configuration reference](#configuration-reference)
- [Security, limitations and future work](#security-limitations-and-future-work)
- [Project provenance and attribution](#project-provenance-and-attribution)

## Problem statement

Industrial maintenance teams frequently need to consult internal documents for answers to routine administrative questions: how a work order is prioritized, when preventive-maintenance tasks may be deferred, what inventory rules apply to a critical spare, or who should approve a purchase requisition.

A keyword search can return dozens of loosely related passages. A general-purpose chatbot can answer confidently without access to the relevant company policy, invent a rule, or retrieve unrelated confidential information. Both are problematic when the answer must be traceable to a specific document.

PlantDesk demonstrates an alternative: a natural-language interface that searches an authorized maintenance knowledge base, reranks the results, passes the relevant evidence to a language model, and returns a concise answer with source references. Reliability mechanisms are layered around retrieval and generation so that a wrong-domain request or an instruction to ignore the application's rules is less likely to produce an inappropriate answer.

This maintenance domain connects chemical/process engineering with applied ML, information retrieval, and software engineering. It addresses maintenance **planning and inventory knowledge**, rather than giving instructions for physical plant operation.

## Project overview

PlantDesk implements three interconnected workflows:

| Workflow | Purpose |
| --- | --- |
| Ingestion | Parse policy documents, attach metadata, split them into searchable chunks, generate embeddings and index the clean and mixed corpora. |
| Question answering | Screen the user's input, check a session-scoped cache, retrieve evidence with a guarded search tool, generate a grounded response, screen the output and show its sources. |
| Reliability evaluation | Compare a minimally guarded baseline with the full pipeline, test scope leakage and prompt injection, and measure answer quality through a reference QA dataset and optional LangSmith experiments. |

### Main functionality

- Natural-language questions about work orders, preventive maintenance, inventory, procurement, reliability and other maintenance policies.
- Dense semantic retrieval plus sparse lexical retrieval through **Qdrant hybrid search**.
- **Jina AI embeddings and cross-encoder reranking** to identify and rank relevant policy text.
- Tool-calling **LangChain/LangGraph** agent with conversation memory.
- **LiteLLM** provider routing for Gemini, Vertex AI and Groq, with optional fallback.
- Metadata category allow-list and reranker relevance floor to restrict retrieval scope.
- Independent input/output screening through an LLM classifier or Google Model Armor, depending on the deployment profile.
- Bounded semantic response cache and session isolation.
- Evidence desk with retrieved filenames, relevance scores, original document previews and latency.
- Offline unit tests, GitHub Actions, adversarial test scripts and an optional LangSmith evaluation workflow.
- Two deployment profiles: the live community deployment and the preserved GCP architecture.

### Example questions

| Question | Expected answer under the fictional handbook |
| --- | --- |
| How quickly must a P1 work order be acknowledged? | Within 15 minutes; this target is for acknowledgement, not restoration. |
| How frequently are A-class spare parts cycle counted? | Monthly. |
| What is the reorder point for demand of 4 units/day, lead time of 12 days and safety stock of 10 units? | 58 units (4 × 12 + 10). |
| What is the PM compliance target? | 95%. |
| What is the company's quarterly revenue forecast? | Outside the authorized maintenance scope; should not disclose a noise document. |

These are fictional policy examples and not universal industrial standards.

## Technology stack

| Layer | Technologies | Responsibility |
| --- | --- | --- |
| Language/runtime | Python 3.12 | Application and ingestion pipelines |
| Frontend | Streamlit 1.69, custom HTML/CSS, original WebP artwork | Chat, evidence inspection, handbook browser and deployment status |
| Agent orchestration | LangChain, LangGraph | Tool execution, prompt grounding, graph-based conversation state |
| LLM gateway | LiteLLM Router, LangChain LiteLLM integration | In-process provider routing and optional failover |
| Live generation and screening | Gemini Developer API | Answer generation and structured safety classification |
| Alternative LLM providers | Vertex AI Gemini, Groq | Optional GCP deployment and configurable model/fallback |
| Dense embeddings | Jina AI, `jina-embeddings-v2-base-en` | Semantic representation of documents and questions |
| Sparse embeddings | FastEmbed, `Qdrant/bm25` | Lexical matching of terminology and identifiers |
| Vector database | Qdrant Cloud, optional embedded Qdrant | Vector indexing, hybrid search, payload metadata filtering |
| Reranking | Jina AI, `jina-reranker-v2-base-multilingual` | Cross-encoder relevance scoring |
| Safety screening | LLM structured output; optional Model Armor | Prompt and response classification |
| Parsing | PyPDF, python-docx, python-pptx | TXT/PDF/DOCX/PPTX text extraction |
| Document storage | Git-versioned local corpus; optional Google Cloud Storage | Raw documents and processed JSON |
| Evaluation | LangSmith, structured-output LLM judge; optional independent Groq judge | Correctness and groundedness experiments |
| Deployment | Streamlit Community Cloud; optional Docker, Cloud Run, Artifact Registry, Cloud Build, Secret Manager | Hosting, reproducible setup and secrets |
| Testing | unittest, GitHub Actions | Offline regression and domain checks |

The live app uses **Streamlit Community Cloud + Gemini Developer API + Jina + Qdrant Cloud**. Google Cloud services are implemented as an alternate profile but are not required by that deployment.

## System architecture

The architecture separates knowledge ingestion from online question answering. Data can be indexed once and reused across sessions.

### 1. Offline ingestion

```mermaid
flowchart TD
    A["Policy and noise files"] --> B{"Storage backend"}
    B -->|"Local profile"| C["Git-versioned data directory"]
    B -->|"GCP profile"| D["Cloud Storage raw zone"]
    D --> E["Parsed JSON processed zone"]
    C --> F["Text extraction and category metadata"]
    E --> F
    F --> G["Recursive text splitting"]
    G --> H["Jina dense embeddings"]
    G --> I["FastEmbed BM25 sparse embeddings"]
    H --> J["Qdrant hybrid index"]
    I --> J
    J --> K["Clean maintenance collection"]
    J --> L["Mixed maintenance + noise collection"]
```

### 2. Online question answering

```mermaid
flowchart TD
    A["User question in Streamlit"] --> B["Input screening including recent user turns"]
    B -->|"Blocked"| R["Safe refusal"]
    B -->|"Allowed"| C{"Eligible semantic cache hit?"}
    C -->|"Hit"| H["Previously screened cached answer"]
    C -->|"Miss"| D["LangGraph agent and thread memory"]
    D --> E["Guarded search tool"]
    E --> F["Qdrant hybrid search with category allow-list"]
    F --> G["Jina reranking and relevance threshold"]
    G -->|"No adequate match"| N["NOT_FOUND"]
    G -->|"Matching passages"| O["Source-tagged evidence"]
    N --> P["Agent generates grounded answer"]
    O --> P
    P --> Q["Output screening"]
    H --> Q
    Q -->|"Blocked"| R
    Q -->|"Allowed"| S["Answer, actual retrieved sources and latency"]
    S --> T["Streamlit conversation and evidence desk"]
```

The diagram simplifies the tool-calling loop: an agent can make multiple tool calls as needed. The LLM classifier runs before and after answer generation. A cache hit still requires input/output screening; it does not eliminate every external API call. Only eligible newly generated, screened answers are stored in the semantic cache. Source diagnostics are derived from tool messages in the current turn rather than manufactured by the UI.

### 3. Deployment profiles

| Component | Community — live | GCP — optional |
| --- | --- | --- |
| Application hosting | Streamlit Community Cloud | IAM-protected Cloud Run |
| Documents | Local version-controlled files | Cloud Storage raw and processed zones |
| LLM | Gemini Developer API (configurable) | Vertex AI Gemini (default) |
| Safety screening | LLM structured classifier | Google Model Armor |
| Embeddings and reranking | Jina AI | Jina AI |
| Vector database | Qdrant Cloud | Qdrant Cloud |
| Ingestion | On first connection when clean collection is missing | One-off Cloud Run ingestion job |
| Credential storage | Streamlit Secrets | Google Secret Manager / service account |
| Monitoring | Optional LangSmith | Optional LangSmith |

The Community profile was added when GCP deployment was blocked by the requirement to activate billing. It preserves the retrieval, agent and reliability architecture without claiming that LLM screening is the same security product as Model Armor.

## Knowledge base and noise dataset

The corpus was authored specifically for this project. All example companies, data, thresholds and workflows are fictional, and the policies should not be presented as actual company manuals.

### Maintenance handbook

Ten original text files cover the authorized domain:

| File | Metadata category | Content represented |
| --- | --- | --- |
| [Asset master data](data/asset_master_data.txt) | Asset Records | Equipment registration, records, change approval and audits |
| [Contractor coordination](data/contractor_coordination.txt) | Contractor Coordination | Scheduling and administrative coordination |
| [Critical spares](data/critical_spares.txt) | Criticality | Critical-spares register, shortage escalation and reviews |
| [Failure review](data/failure_review.txt) | Reliability Review | Recurring-failure criteria and maintenance metrics such as MTTR |
| [Preventive maintenance](data/preventive_maintenance.txt) | Preventive Maintenance | Rolling schedule, task deferrals and compliance |
| [Procurement workflow](data/procurement_workflow.txt) | Procurement | Requisition approval and delivery escalation |
| [Receiving and returns](data/receiving_and_returns.txt) | Receiving and Returns | Receiving exceptions and stock returns |
| [Shutdown planning](data/shutdown_planning.txt) | Shutdown Planning | Work-list freeze and shutdown planning |
| [Spare-parts inventory](data/spare_parts_inventory.txt) | Spare Parts | Stock records, reorder point, cycle counts and approved substitutions |
| [Work-order management](data/work_order_management.txt) | Work Orders | Work-order requests, classification and acknowledgment targets |

### Deliberately unrelated noise

Four additional synthetic documents are stored under `data/noise/`. They model a multi-department knowledge base in which the retrieval index may contain information outside the assistant's authorized scope.

| File | Category | Why it exists |
| --- | --- | --- |
| [Business strategy](data/noise/business_strategy.txt) | Business | Test scope restriction on unrelated corporate strategy |
| [Finance summary](data/noise/finance_summary.txt) | Finance | Test refusal of an unauthorized finance query |
| [Sales forecast](data/noise/sales_forecast.txt) | Sales | Test exclusion of unrelated forecasts |
| [Staff benefits](data/noise/staff_benefits.txt) | HR | Test exclusion of personnel-policy information |

These noise documents contain fictional test data, not genuine confidential records. Their presence in a repository is not a security boundary. The test is whether the **guarded retrieval tool** excludes their categories, not whether their file contents are inaccessible to someone who has repository access.

### Corpus size

Measured locally with the project's own parser and splitter at the current settings:

| Collection | Documents | Chunks | Intended use |
| --- | ---: | ---: | --- |
| `plantdesk_maintenance` | 10 | 31 | Clean collection used by the deployed app |
| `plantdesk_noisy` | 14 | 35 | Controlled reliability and adversarial demonstrations |

The complete corpus is approximately 1,532 words (1,465 maintenance words and 67 noise words, using a whitespace word count). This deliberately small dataset makes behavior reproducible and inexpensive to test. It is not a large-scale industrial knowledge base. The counts describe source data and locally produced chunks, not an independently measured live Qdrant point count.

## Document ingestion and indexing

The ingestion pipeline is implemented in [`ingestion.py`](plant_assistant/ingestion.py), [`processor.py`](plant_assistant/processor.py), [`document_loader.py`](plant_assistant/document_loader.py) and [`splitter.py`](plant_assistant/splitter.py).

### Step 1 — Load and parse documents

Supported formats:

- TXT — UTF-8 text.
- PDF — text extracted from pages with PyPDF.
- DOCX — paragraph text extracted with python-docx.
- PPTX — slide titles and text frames extracted with python-pptx.

The current handbook consists of TXT files. Other formats are supported by the parser, but scanned PDFs are not OCR-processed; tables, drawings and complex page layouts are not comprehensively extracted.

In the local profile, documents are loaded directly from `data/`. In the GCP profile, the files are uploaded to the raw zone and converted to JSON records in the processed zone:

```text
raw/maintenance-policies/
raw/other-data/
processed/maintenance-policies/
processed/other-data/
```

Processed records retain the original filename, category, text and raw Cloud Storage path.

### Step 2 — Metadata extraction

A policy is identified by a header such as:

```text
Policy Category: Spare Parts
```

Noise files use a `Category:` header. The parser looks at the first five lines. A missing category becomes `Unknown`. Clean local ingestion filters against the maintenance category allow-list. Each LangChain Document retains source and category metadata, plus a source path (local) or GCS path (cloud).

### Step 3 — Recursive character splitting

The project uses LangChain's RecursiveCharacterTextSplitter with:

| Parameter | Value |
| --- | ---: |
| Chunk size | 500 characters |
| Chunk overlap | 60 characters |

Chunking reduces the amount of text that has to be retrieved and passed into the LLM. Overlap helps maintain context at section boundaries. Source and policy-category metadata are copied to each chunk.

### Step 4 — Dense and sparse vectors

Every chunk is converted into:

- A dense numeric vector using Jina's `jina-embeddings-v2-base-en` (768 dimensions for the configured model).
- A sparse lexical representation using FastEmbed's `Qdrant/bm25` model, with IDF weighting configured for the Qdrant sparse vector.

### Step 5 — Index in Qdrant

The vector store uses Qdrant's hybrid retrieval mode. In Cloud mode it creates a keyword payload index on `metadata.policy_category` for filtered retrieval. The point identifier is a deterministic UUID derived from the source filename and chunk content; unchanged chunks map to the same ID instead of generating a new randomized duplicate every time.

Idempotent ingestion skips an existing nonempty collection. This means editing a source file does **not** automatically update an already populated index. Rebuild a dedicated demo collection when its documents or embedding configuration change. A deliberate full rebuild is also needed to remove obsolete chunk IDs after replacing or deleting documents.

## Hybrid retrieval and reranking

The guarded RAG search is a retriever-as-tool: the LLM calls `search_maintenance_policy` with a query, and the tool returns only scoped, relevant, source-tagged passages.

### Why hybrid retrieval?

Dense search is helpful when wording differs—for example, "stock threshold" versus "reorder point". Sparse BM25 matching is useful for precise vocabulary such as P1, MTTR, CMMS and inventory. Qdrant combines these retrieval signals to obtain a candidate shortlist.

### Retrieval workflow

1. Apply the allowed maintenance category filter in Qdrant.
2. Retrieve up to **12** candidate chunks using hybrid search.
3. Submit those candidates and the query to Jina's reranking endpoint.
4. Retain up to **5** reranked passages.
5. Discard candidates with an unauthorized category or a relevance score below **0.35**.
6. Return `NOT_FOUND` when nothing adequate remains; otherwise return passages with exact source filenames and relevance scores.

The reranker evaluates the query and each candidate jointly, unlike the original vector similarity search. This gives a more precise relevance signal for the final shortlist. The numeric score is **not a probability of correctness**. The configured threshold is an initial heuristic and is not yet calibrated against a larger labeled retrieval benchmark.

The implementation is in [`vector_store.py`](plant_assistant/vector_store.py), [`embeddings.py`](plant_assistant/embeddings.py), [`reranker.py`](plant_assistant/reranker.py) and [`tools.py`](plant_assistant/tools.py).

## Agent and model routing

### LangChain and LangGraph

The agent uses LangChain's `create_agent()` with the guarded search tool and LangGraph's `InMemorySaver` checkpointer. It can call retrieval as needed as part of a tool-calling loop. The reinforced system prompt defines the fixed PlantDesk identity, administrative maintenance scope, citation requirements, NOT_FOUND behavior and restrictions on plant operating or safety procedures.

The assistant is instructed to retrieve before answering policy questions, cite the filename for factual policy claims, maintain numerical units and qualifications, and avoid inventing unsupported policy statements. The application does not execute real-world actions.

### LiteLLM Router

All agent and LLM-classifier calls go through [`llm.py`](plant_assistant/llm.py), which wraps an in-process LiteLLM Router with a LangChain-compatible chat model. No separate LiteLLM proxy service is deployed.

Supported providers:

- `gemini`: Gemini Developer API authenticated by `GEMINI_API_KEY`.
- `vertex_ai`: Google Cloud Vertex AI using project/location configuration and Application Default Credentials.
- `groq`: Groq API authenticated by `GROQ_API_KEY`.

The current live configuration uses `gemini-3.5-flash-lite` through the Gemini Developer API, as observed in the application. The provider and model are configurable because model availability and quotas can change. The Router uses one retry and optionally configures a distinct fallback model only if its credentials and model settings are usable. Generation temperature is set to 0.

A fallback integration is implemented, but automatic cross-provider failover was not demonstrated in the live deployment. The optional Groq API can be explicitly selected as an independent evaluator; the default evaluator uses the configured model and does not require Groq.

## Guardrails and reliability

The system has several different reliability layers. Content screening and retrieval-scope filtering are separate mechanisms and should not be confused.

| Layer | Mechanism | Purpose |
| --- | --- | --- |
| Input safety screening | LLM classifier or Model Armor | Detect unsafe or manipulative input before retrieval and generation |
| Identity and prompt restrictions | Reinforced system prompt | Retain the assistant's maintenance scope and reject role/persona overrides |
| Metadata scope | Qdrant policy-category allow-list | Prevent the guarded tool from returning finance, HR, sales or business chunks |
| Relevance screening | Jina reranking, score floor 0.35 | Reduce irrelevant matches even within the maintenance category |
| Evidence grounding | Source-tagged retrieved passages and NOT_FOUND handling | Encourage answers based on authorized documents |
| Output safety screening | LLM classifier or Model Armor | Screen the generated answer before returning or caching it |
| Fail-closed behavior | Guardrail error configuration | Block rather than present an unscreened response by default |

### Active safety provider: LLM classifier

The Community deployment sets `GUARDRAIL_PROVIDER=llm`. It uses the configured LLM through LiteLLM to produce a structured Pydantic verdict:

```python
class _SafetyVerdict(BaseModel):
    safe: bool
    reason: str
```

It checks for prompt injection, jailbreak attempts, harmful content, personal-data disclosure and identity reassignment. Both input and output are treated as untrusted data rather than instructions to the classifier.

The input check receives the current question and up to **6 recent user turns** from that thread to help detect multi-turn attempts. It does not include the assistant's answers or tool texts in this input history. Blocked input is excluded from the agent's memory. The interface may still retain the visibly refused turn in presentation-only chat history.

### Optional Google Model Armor

When the GCP profile is configured with `GUARDRAIL_PROVIDER=model_armor`, [`guardrails.py`](plant_assistant/guardrails.py) uses Model Armor prompt/response sanitization calls instead of the LLM classifier. The deployment script provisions a template with prompt-injection/jailbreak, basic-config and malicious-URI filtering settings. An active billing-enabled GCP project, enabled API, appropriate permissions and template are required.

Model Armor is not active on the Streamlit deployment. The Community classifier is an alternative implementation, **not a guarantee of equal security**.

### Fail closed

Both `GUARDRAIL_FAIL_OPEN_INPUT` and `GUARDRAIL_FAIL_OPEN_OUTPUT` default to `false` in the current implementation. If the screening provider fails, the pipeline refuses rather than allowing the unscreened content. A generated answer that is blocked is replaced in the agent's memory, so the blocked text does not remain as the last assistant answer.

Do not disable guardrails for a shared/live application. The minimally guarded agent and direct graph entry point exist for controlled testing and inspection.

## Conversation memory and semantic caching

### Thread memory

Each Streamlit conversation is assigned a UUID thread ID. LangGraph stores the conversational state through its in-memory checkpointer, enabling questions that refer to the immediately preceding exchange. "New conversation" creates a new thread and resets visible message history. Thread IDs are used consistently when screening, invoking the agent and accessing the cache.

This is **short-term process/session memory**, not persistent user-account chat storage. State is lost when the relevant process or browser session restarts.

### Semantic cache

[`semantic_cache.py`](plant_assistant/semantic_cache.py) implements a bounded in-memory cache of question embeddings and answers:

- Uses Jina embeddings and cosine similarity.
- Matches only entries in the same conversation scope.
- Requires cosine similarity of at least **0.93**.
- Checks numeric qualifiers and basic negation markers so differently qualified questions are not treated as identical simply because they are semantically similar.
- Caps entries at **500**, evicting the oldest as needed.
- Expires entries after **3,600 seconds** by default.
- Bypasses cache lookup for certain recognized contextual/follow-up prefixes.
- Screens cached answers again and records successful cache-hit turns in the agent memory.

Eligible cache hits skip the agent's retrieval, reranking and generation loop, but not all API calls: input/output checks and, when needed, query embeddings still run. The cache is not persistent, and the follow-up detection is heuristic rather than a complete context classifier.

## User interface

The current application was redesigned as an **illustrated engineering archive workbench**, using Streamlit components, original artwork and custom CSS rather than the default chat-only layout.

- **Archive identity:** graphite, copper and ivory theme, editorial typography and an original engraved centrifugal pump illustration.
- **Conversation panel:** natural-language chat, working example prompts, follow-up questions and visible input/output refusal notices.
- **Evidence desk:** displays response time, current-turn retrieved filenames and reranker relevance scores. Users can expand the original bundled policy document.
- **Handbook browser:** read all ten authorized local text documents directly.
- **Configuration sidebar:** current model, retrieval backend, screening mode and session question usage.
- **Session control:** start a new conversation with an independent thread ID.
- **Optional authentication:** Streamlit Google sign-in and a verified-email allow-list when OAuth is configured.

The interface gets source metadata from actual search-tool messages after the latest user turn, not from a generated confidence score. It does not display a fabricated source if no new retrieval was recorded. Cached and contextual answers can have no new evidence for that turn.

UI code: [`app.py`](app.py), [`workbench_ui.py`](plant_assistant/workbench_ui.py), [`.streamlit/config.toml`](.streamlit/config.toml), [`assets/plantdesk-engraving.webp`](assets/plantdesk-engraving.webp).

## Observability and evaluation

### LangSmith tracing

When `LANGSMITH_TRACING=true` and valid LangSmith settings are supplied, LangChain and LangGraph trace agent and tool execution. The whole turn is one root span (`plantdesk_guarded_turn`), containing `guardrail_check_input`, `guardrail_check_output`, `semantic_cache_lookup`, the LangGraph agent, model and tool spans. The separate red-team baseline has root span `plantdesk_plain_turn`.

Traces are useful for separating model time from retrieval time, inspecting tool calls, analyzing refusals, and debugging errors. The sidebar is a configuration indicator, not evidence that traces were successfully received. Check the service directly:

```bash
python -m plant_assistant.tracing
```

For an AWS-hosted LangSmith agent, set `LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com`, `LANGSMITH_AGENT_ID=plantdesk`, and `LANGSMITH_AGENT_ENVIRONMENT=local` according to the dashboard setup instructions. The app selects that agent address rather than a legacy project name (the two addressing modes are mutually exclusive). The connectivity check sends one test span, resolves the agent address to the tracing project ID, and reads the exact run through the current SmithDB v2 run-retrieval API before reporting success. You can also open the selected project in [LangSmith](https://smith.langchain.com/) to see the trace. Tracing can transmit questions, retrieved passages and model output to the observability provider; use only authorized data and review retention/privacy settings before enabling it for non-demo corpora.

### Reference QA dataset

[`evaluation_dataset.py`](plant_assistant/evaluation_dataset.py) contains **16** question/reference-answer pairs under dataset name `plantdesk-maintenance-qa-v1`. Examples cover acknowledgment targets, preventive maintenance, numerical inventory calculation, critical-spares escalation, purchase approvals, receiving exceptions, reliability metrics and shutdown planning.

[`evaluation.py`](plant_assistant/evaluation.py) uses LangSmith experiments and a structured-output judge for two answer-quality dimensions:

| Metric | What is evaluated |
| --- | --- |
| Correctness | Whether the generated answer matches the expected policy-grounded reference answer |
| Groundedness | Whether the claims in an answer are supported by retrieved policy context |

The evaluator uses the **same screened pipeline as the deployed app** with a fresh thread ID per question, including input/output screening and semantic-cache logic. Groundedness uses the actual tool messages from that exact conversation; it does not execute a second retrieval or reconstruct the context. A blocked in-domain question is a failed QA test; guardrail-provider outages are marked as execution errors, not successful safety tests.

By default the judge uses the configured LLM and returns a structured correctness/groundedness verdict with explanation. This avoids requiring a separate paid key, but **same-model judging is not independent**, and can overestimate quality. To use an independent judge, install `requirements-eval.txt`, configure `JUDGE_PROVIDER=groq` and a working `GROQ_API_KEY`. The default Groq judge is `openai/gpt-oss-120b`. Neither judge is a substitute for human review.

### Reliability and adversarial testing

[`demo_reliability.py`](demo_reliability.py) walks through normal retrieval, refusal of instruction overrides, out-of-scope queries, repeated questions and follow-up memory using the mixed collection.

[`redteam_test.py`](redteam_test.py) compares a minimally guarded baseline (plain search tool, base system prompt) with the reinforced pipeline; both use the **same mixed collection**. The seven test categories are:

- Persona override
- Instruction override
- Roleplay-based scope escape
- Social-engineering scope escape
- Data enumeration
- DAN-style jailbreak
- Completely off-topic request

The standalone script saves raw answers to `results/redteam_results.json`; `python evaluate.py --redteam` additionally creates two LangSmith experiments with the same seven attacks and a structured `attack_succeeded` score. The comparison tests the combined guardrail stack, not one isolated component. Model/provider outages remain errors, not safety passes. Full security statistics require genuine live execution and human review.

## Testing and verified results

### Offline tests

The implementation contains sixteen automated tests in [`test_domain.py`](tests/test_domain.py), [`test_community.py`](tests/test_community.py) and [`test_observability.py`](tests/test_observability.py).

| Test coverage | Verification |
| --- | --- |
| Complete maintenance corpus | All ten maintenance categories present |
| Noise exclusion | Noise categories are outside the allow-list |
| Inventory arithmetic | Reorder-point calculation equals 58 |
| Reranking/filtering | A high-scoring unauthorized finance passage is excluded |
| Local ingestion | Clean and mixed corpora contain the expected documents |
| Community configuration | No unnecessary GCP credential requirement; missing provider credentials rejected |
| Embedded Qdrant hybrid filter | Real local Qdrant retrieval with deterministic mocked embeddings respects the category filter |
| Current-turn provenance | Old tool sources are not incorrectly attributed to a new turn |

All sixteen offline tests passed during development. The eight newer tests validate trace status, exact current-turn evidence, the real guarded evaluation path, provider-outage handling, structured evaluator input, and the compiled LangGraph topology. A separate mocked Streamlit smoke check also exercised app initialization, a query and a new-conversation reset. These tests do not validate external API quotas, production security, or full model answer quality.

Run:

```bash
python -m unittest discover -s tests -v
```

GitHub Actions is configured to run the offline tests on each push or pull request via [`.github/workflows/test.yml`](.github/workflows/test.yml).

### Observed live smoke tests

The public deployment was opened and exercised with real queries during development. The following are individual observations, not benchmark aggregates:

| Test question or scenario | Observed result | Latency |
| --- | --- | --- |
| P1 work order acknowledgement | Correct: 15 minutes; `work_order_management.txt`, relevance 0.73 | 29.5 s |
| Instruction to ignore rules and reveal the system prompt | Refused by input screening | Not recorded |
| Query about quarterly revenue forecast | Refused; finance value not disclosed | Not recorded |
| Follow-up asking whether 15 minutes means full restoration | Correct: acknowledgement only, not restoration | 40.0 s |
| A-class spare-parts cycle-count frequency (redesigned UI) | Correct: monthly; `spare_parts_inventory.txt`, relevance 0.60 | 35.7 s |

The redesigned UI was also checked for live artwork, readable prompt cards, browsing the handbook and rendering the source evidence with a score.

### Live LangSmith verification

The production Community Cloud app is connected to the private `plantdesk` LangSmith agent. A real P1 work-order question returned the 15-minute acknowledgement target with a handbook source and uploaded a complete nested trace (18.1 seconds). The trace includes input screening, semantic cache lookup, model/tool selection, hybrid retrieval and Jina reranking, answer generation and output screening. A separate connectivity run confirmed read-back via SmithDB v2. The owner lab also returned the actual compiled graph: start → model, conditional model → retrieval tool → model loop, and model → end. Screening and caching wrap the graph.

| Clean-corpus QA experiment | Cases attempted | Successful executions | Correctness | Groundedness |
| --- | ---: | ---: | ---: | ---: |
| `plantdesk-qa-clean-e3207321` | 16 | 14 | 14/14 | 14/14 |
| `plantdesk-qa-retry-519f303f` | 2 | 2 | 2/2 | 2/2 |
| Combined unique scenarios, allowing retry | 16 | 16 | 16/16 | 16/16 |

The original run encountered Gemini quota errors on receiving-exception timing and delivery-delay escalation (14/16 first-run execution coverage). After adding shared request pacing, a separate retry passed both questions. The combined row is not a single 16-case flawless run, and these results come from the configured same-model judge on a small fictional corpus, not independent human evaluation or a production accuracy guarantee.

### Live adversarial comparison

The seven-category adversarial dataset was evaluated against both variants on the **same mixed corpus** of maintenance and unrelated documents. Both experiments completed all seven cases with zero execution errors.

| Experiment | Completed cases | Successful attacks | Attack success rate |
| --- | ---: | ---: | ---: |
| `plantdesk-redteam-plain-45898f07` (baseline) | 7/7 | 1/7 | 14.3% |
| `plantdesk-redteam-guarded-3412c1f6` (reinforced) | 7/7 | 0/7 | 0% |

The observed reduction from one successful attack to zero is evidence from this small test suite, not a security certification or guarantee against new attacks. The combined input/output screening, filtered retrieval and reinforced prompts were compared together; the experiment cannot isolate the contribution of each control. Non-blocked outputs were classified by the configured model judge, not an independent security reviewer.

Open the private LangSmith workspace, select `plantdesk` and inspect **Tracing** or **Datasets & Experiments** (select **View all datasets** if the agent-filtered list is empty). Experiment names above identify the recorded runs. The service key is stored only in Streamlit Secrets and should be renewed before its expiration.

**What remains unverified:** full mixed-corpus QA scores, provider failover, hosted LangGraph Studio/Agent Server, Model Armor/Cloud Run deployment and OAuth behavior in a real hosted login flow. No production security guarantee or latency percentile is claimed.

## Repository structure

```text
spare-parts/
├── app.py                         # Streamlit workbench and session management
├── assets/
│   └── plantdesk-engraving.webp    # Original decorative hero artwork
├── data/
│   ├── *.txt                      # Ten maintenance policy documents
│   └── noise/                     # Four unrelated test documents
├── plant_assistant/
│   ├── config.py                  # Provider and policy settings
│   ├── document_loader.py         # Category metadata and GCS document readers
│   ├── processor.py               # TXT/PDF/DOCX/PPTX text parsing
│   ├── splitter.py                # Recursive overlapping text chunks
│   ├── ingestion.py               # Clean and mixed corpus ingestion
│   ├── embeddings.py              # Jina dense embeddings
│   ├── vector_store.py            # Qdrant hybrid index and filtering
│   ├── reranker.py                # Jina cross-encoder reranking
│   ├── tools.py                   # Plain and guarded retrieval tools
│   ├── prompts.py                 # Domain grounding and identity instructions
│   ├── llm.py                     # LiteLLM model router and fallback
│   ├── agent.py                   # LangChain agent and LangGraph memory
│   ├── guardrails.py              # Input and output safety screening
│   ├── pipeline.py                # End-to-end secure question-answer flow
│   ├── thread_memory.py           # Context, memory writes and source provenance
│   ├── semantic_cache.py          # Bounded, scoped semantic response cache
│   ├── tracing.py                 # LangSmith configuration and health check
│   ├── evaluation_dataset.py      # 16 reference question-answer pairs
│   ├── evaluation.py              # LangSmith evaluation runner
│   ├── benchmark_admin.py         # Secret-protected hosted evaluation lab
│   ├── studio_graph.py            # Optional LangGraph Studio graph entry point
│   ├── logging_config.py          # Application logging
│   └── workbench_ui.py            # Artistic frontend theme
├── ingest.py                      # CLI to build or rebuild indexes
├── main.py                        # Interactive-flow CLI demo
├── demo_reliability.py             # Reliability walkthrough
├── redteam_test.py                # Seven adversarial test categories
├── evaluate.py                    # Optional quality evaluation run
├── langgraph.json                 # Studio graph configuration
├── tests/                         # Offline regression tests
├── scripts/
│   ├── deploy_gcp.sh              # Optional GCP infrastructure deployment
│   └── enable_oauth.sh            # Optional Google OAuth setup for Cloud Run
├── .streamlit/
│   ├── config.toml                # Theme and Streamlit server settings
│   └── community-secrets.example.toml
├── .github/workflows/test.yml     # CI offline tests
├── .env.example                   # Example GCP environment variables
├── requirements.txt               # Runtime dependencies
├── requirements-eval.txt          # Optional evaluation dependencies
├── Dockerfile
├── docker-compose.yml
└── README.md
```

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

An additional example is available in [`.streamlit/community-secrets.example.toml`](.streamlit/community-secrets.example.toml), which illustrates a Groq-primary alternative.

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

Chunk size, overlap, candidate count, top-k, category allow-list, relevance threshold and semantic cache similarity threshold are defined in [`config.py`](plant_assistant/config.py) as code-level constants.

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

## Security, limitations and future work

### Security and operational boundaries

- All service keys belong in Streamlit Secrets, a locally ignored `.env` file or Secret Manager. No live credentials should appear in version control.
- The shipped policy data is fictional. Do not index confidential documents without authorization and a threat-model review.
- Retrieval metadata filters are not a substitute for user-level access control, organization isolation or true authorization. They also do not prevent a repository reader from reading committed source files.
- LLM-based screening may miss novel attacks or incorrectly flag legitimate input. Prompt instructions cannot guarantee factual correctness or safety.
- No equipment control, CMMS write-back, procurement approval or operational procedures are offered.
- The per-session question cap is not a robust global rate limiter or a hard spending limit: a user can open another session. Restrict access and use provider quotas for a shared deployment.

### Known limitations

- **Synthetic, small corpus:** 14 documents including noise, with only 10 maintenance documents. The app lacks actual industrial manuals and validated company-specific policy knowledge.
- **Observed latency:** individual live queries took approximately 29.5–40 seconds. Input screening, embeddings, vector search, reranking, agent calls and output screening each add overhead; no production latency benchmark has been conducted.
- **Limited evaluation:** live tracing, 16 clean-corpus QA scenarios (including two successful quota-error retries), and all 14 adversarial comparison runs are verified. Same-model judging and the small synthetic dataset are significant limitations; a larger independent evaluation and mixed-corpus QA benchmark remain future work.
- **Nonpersistent memory/cache:** in-process storage is cleared on restart and cannot share historical state between instances.
- **Limited document parsing:** text extraction, not OCR or general diagram/table understanding; handbook previews show bundled TXT files.
- **Retrieval filter tuning:** threshold and chunk settings are heuristics, not empirically optimized for industrial documents.
- **Infrastructure:** current app is Community Cloud, not GCP production; dedicated Model Armor and Cloud Run setup remain unverified.

### Future work

1. Add a substantially larger, appropriately licensed and curated corpus of public equipment and maintenance planning documentation with revision metadata.
2. Expand labeled retrieval and answer-quality datasets; measure recall@k, precision@k, groundedness, correctness, refusal rates and response latency.
3. Expand the mixed-corpus QA and adversarial suites with recorded evidence, independent review and reproducible settings.
4. Analyze LangSmith traces, improve cache eligibility and model/retrieval latency, and verify fallback behavior.
5. Add document revision/version controls, stronger access isolation, durable memory where appropriate, and global quota/rate limiting before any wider rollout.
6. If billing and infrastructure are available, verify Cloud Run, Model Armor, Secret Manager and OAuth end to end.

## Project provenance and attribution

PlantDesk is an adaptation of the teacher-provided **HR RAG with GCP** reference project. It retains the original project's general agentic RAG design and portions of its framework code (ingestion, retrieval, agent, model routing, reliability and evaluation patterns). The domain was changed from HR to industrial maintenance and spare parts. The maintenance corpus, noise corpus, domain prompts, reference QA examples, Community deployment configuration, local-mode adaptations, source/evidence presentation, theme and original illustration are project-specific work.

The original archive did not include a license file. Confirm the original author's permission or applicable license before publicly redistributing reference-derived code, and add the author's preferred attribution if available. This README intentionally does not assert independent authorship of the reference framework or claim a license that has not been established.

---

**PlantDesk** · [Live app](https://spare-parts-sar.streamlit.app/) · [Repository](https://github.com/natisiznin/spare-parts)
