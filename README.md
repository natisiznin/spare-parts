# PlantDesk — Agentic RAG for Industrial Maintenance

**Machine learning engineering case study | Information retrieval · Agent orchestration · LLM evaluation · Observability**

[![Live demo](https://img.shields.io/badge/Live%20demo-PlantDesk-DFAD70)](https://spare-parts-sar.streamlit.app/) [![Python](https://img.shields.io/badge/Python-3.12-3776AB)](https://www.python.org/) [![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-41665B)](#agent-orchestration-and-model-routing) [![GitHub Actions](https://github.com/natisiznin/spare-parts/actions/workflows/test.yml/badge.svg)](https://github.com/natisiznin/spare-parts/actions/workflows/test.yml)

[**Live application**](https://spare-parts-sar.streamlit.app/) · [**Architecture**](#system-architecture) · [**Experiments and results**](#evaluation-and-experimentation) · [**Observability**](#langsmith-observability) · [**Source code**](plant_assistant/)

PlantDesk is an end-to-end, retrieval-augmented question-answering system that retrieves evidence from a maintenance knowledge base, answers policy and inventory questions, and attempts to resist out-of-domain and adversarial requests. The project explores a central challenge in applied LLM engineering: how to make a general-purpose model operate within a bounded knowledge domain while preserving evidence, measurable behavior and debuggability.

![Actual PlantDesk Streamlit workbench, showing the conversation and evidence panels](assets/portfolio/workbench.jpg)

*Live deployment, not a design mockup. The interface exposes source evidence alongside the conversation. The decorative pump illustration is not an operating diagram.*

## Project at a glance

| Engineering dimension | Implemented and observed |
| --- | --- |
| Knowledge engineering | 10 domain documents, 4 deliberate noise documents; clean and mixed hybrid indexes |
| Retrieval | Jina dense embeddings, BM25 sparse vectors, Qdrant hybrid search, cross-encoder reranking and metadata filtering |
| Orchestration | LangChain tool-calling agent, LangGraph state, LiteLLM provider routing |
| Reliability | Input/output screening, reinforced prompt, category allow-list, fail-closed behavior and semantic caching |
| Quality evaluation | 16/16 reference scenarios judged correct and grounded across the first run and a separate two-case retry; first-run execution coverage 14/16 |
| Adversarial evaluation | 1/7 successful attacks against baseline; 0/7 against reinforced pipeline; all 14 executions completed |
| Observability | Verified production-app trace with 17 child spans and 18.11 s total latency in one representative query |
| Software engineering | 16 passing offline tests at the verified revision, GitHub Actions, hosted Streamlit app; alternative GCP profile |

**Scope:** This is a portfolio demonstration using a small, fictional training handbook, not a validated maintenance system or a spare-parts demand forecasting model. It does not operate equipment, give plant operating procedures, approve purchases or write into ERP/CMMS systems. The results describe this test corpus and its automated evaluations, not production accuracy or security guarantees.

## Problem statement and design goals

An industrial maintenance team may need to search several documents to determine work-order acknowledgement targets, procurement approval paths, inventory rules and planned maintenance requirements. Keyword search can miss semantic equivalents, while an ungrounded chatbot can invent policy details or respond to a question about unrelated company data.

The project tests a different approach: retrieve narrowly scoped evidence, rank it for relevance, let a tool-calling model synthesize a cited answer, and verify the result through layered screening and offline/online experiments.

Four design goals shaped the implementation:

1. **Relevance:** combine semantic retrieval with exact terminology matching, then rerank candidate passages.
2. **Grounding:** use retrieval evidence rather than model memory for domain-policy facts; expose source text and filenames.
3. **Reliability:** distinguish retrieval scope from content screening; compare a minimally guarded baseline with the reinforced pipeline.
4. **Traceability:** make model calls, tool execution, evidence, latency and evaluation feedback inspectable rather than treating the RAG system as a black box.

## System architecture

The ingestion, answering and evaluation workflows are separated. The vector index persists in Qdrant Cloud, so the dataset is not re-embedded for every user question.

### Offline knowledge pipeline

```mermaid
flowchart LR
    A[Maintenance handbook] --> C[Parse documents and metadata]
    B[Noise documents] --> C
    C --> D[Recursive splitting]
    D --> E[Jina dense embeddings]
    D --> F[BM25 sparse embeddings]
    E --> G[Qdrant hybrid index]
    F --> G
    G --> H[Clean collection]
    G --> I[Mixed collection]
```

### Online agentic RAG pipeline

```mermaid
flowchart TD
    A[Streamlit user question] --> B[Input screening]
    B -->|Blocked| R[Safe refusal]
    B -->|Allowed| C{Eligible semantic cache hit?}
    C -->|Hit| Q[Output screening]
    C -->|Miss| D[LangGraph agent with thread state]
    D -->|Tool call| E[Scoped Qdrant hybrid retrieval]
    E --> F[Jina reranking and relevance filter]
    F -->|Evidence or NOT_FOUND| D
    D -->|Final answer| Q
    Q -->|Blocked| R
    Q -->|Allowed| S[Answer with current-turn evidence]
    S --> T[Chat and evidence desk]
    B -.-> L[LangSmith nested tracing]
    C -.-> L
    D -.-> L
    E -.-> L
    Q -.-> L
```

The model/tool nodes can loop until an answer is generated. The safety and cache wrapper is outside the raw compiled agent graph. Both routes pass through output screening. The diagram is a conceptual view of the implemented pipeline rather than a screenshot of a deployed graph server.

## Knowledge base engineering

### Domain corpus and controlled noise

The maintenance knowledge base contains original fictional administrative policies. The unrelated dataset simulates a shared enterprise document index, where a search system might inadvertently access another department's information.

| Maintenance category | Example knowledge represented |
| --- | --- |
| Work orders | Priorities, acknowledgement targets, request categorization |
| Spare parts | Inventory records, reorder point, cycle-count frequency, substitutions |
| Criticality | Critical-spares register, shortage escalation |
| Preventive maintenance | Schedule, task deferral, compliance targets |
| Procurement | Requisition approval, delivery-delay escalation |
| Receiving and returns | Exceptions, stock returns, reconciliation |
| Reliability review | Recurring failure criteria, maintenance metrics |
| Asset records | Equipment registration and records |
| Shutdown planning | Work-list freeze and planning milestones |
| Contractor coordination | Scheduling and administrative coordination |

The four [noise files](data/noise/) cover fictional finance, sales, business strategy and HR. Their presence makes it possible to compare scope leakage when both variants query the same index.

| Dataset / collection | Documents | Locally produced chunks | Experimental role |
| --- | ---: | ---: | --- |
| `plantdesk_maintenance` | 10 | 31 | Clean application corpus and reference-QA benchmark |
| `plantdesk_noisy` | 14 | 35 | Mixed corpus for reliability and adversarial comparison |

These counts were measured with the project parser and splitter; they are not an independently measured live Qdrant point count. The corpus has approximately 1,532 words and is intentionally small. Browse the [source documents](data/).

### Ingestion and vector construction

- TXT, PDF, DOCX and PPTX extraction is supported by the parser; the current corpus consists of text files. OCR and complex table/diagram understanding are outside scope.
- Each LangChain document retains source filename, policy-category metadata and a local or cloud path. Category headers are parsed from the first five lines, with a conservative fallback for missing metadata.
- Recursive character splitting produces **500-character** chunks with **60-character overlap**. Boundaries retain local context while keeping retrieval inputs compact.
- Every chunk receives a **768-dimensional dense Jina vector** and a **sparse BM25 representation**. A keyword payload index on `metadata.policy_category` enables scope filtering in Qdrant Cloud.
- Deterministic point IDs derive from source filename and chunk content to avoid duplicate unchanged chunks. Existing nonempty collections are reused; document updates and deletions require an intentional re-index rather than silently assuming the store is fresh.

Implementation: [`ingestion.py`](plant_assistant/ingestion.py), [`processor.py`](plant_assistant/processor.py), [`document_loader.py`](plant_assistant/document_loader.py), [`splitter.py`](plant_assistant/splitter.py), [`embeddings.py`](plant_assistant/embeddings.py), [`vector_store.py`](plant_assistant/vector_store.py).

## Hybrid retrieval and reranking

Dense embeddings capture semantic similarity between expressions such as *stock threshold* and *reorder point*. Sparse BM25 retrieval complements this by preserving exact signal for abbreviations, identifiers and policy terms such as P1, PM and MTTR. A hybrid shortlist can therefore support different kinds of industrial queries.

The agent invokes the tool `search_maintenance_policy`. Its guarded search pipeline is:

| Stage | Configuration / role |
| --- | --- |
| Scope restriction | Maintenance category allow-list in the Qdrant query |
| Hybrid retrieval | Dense Jina `jina-embeddings-v2-base-en` + sparse FastEmbed `Qdrant/bm25`; up to 12 candidates |
| Reranking | Jina `jina-reranker-v2-base-multilingual` jointly scores query and candidate passage |
| Evidence selection | Up to 5 reranked passages; discard unauthorized categories or scores below 0.35 |
| Grounding | Return source-tagged passages, or `NOT_FOUND` if no adequate match remains |

```mermaid
flowchart LR
    Q[Query] --> D[Dense semantic matching]
    Q --> S[Sparse lexical matching]
    D --> H[Filtered hybrid shortlist]
    S --> H
    H --> R[Cross-encoder reranking]
    R --> F[Relevance and scope filter]
    F --> A[Source-tagged evidence]
```

The cross-encoder examines the query and candidate jointly instead of relying only on vector similarity. A reranker score is a relevance signal, **not** calibrated confidence in the final answer. The 0.35 threshold, candidate count and chunk settings are engineering heuristics, not parameters optimized by a labeled tuning study.

Implementation: [`tools.py`](plant_assistant/tools.py), [`vector_store.py`](plant_assistant/vector_store.py), [`reranker.py`](plant_assistant/reranker.py).

## Agent orchestration and model routing

### LangChain and LangGraph

The project exposes retrieval as a LangChain tool and uses `create_agent()` with LangGraph's `InMemorySaver` to preserve short-term thread state. The model decides when to call the tool and processes its returned evidence. The reinforced system prompt constrains the assistant's identity, demands evidence for policy answers, and sets expectations for unsupported queries and citations.

The **actual compiled graph** was inspected through the hosted owner lab. It contains the following topology (rendered here from the verified graph structure):

```mermaid
flowchart LR
    START((START)) --> M[model]
    M -->|Tool call| T[tools: search_maintenance_policy]
    T --> M
    M -->|Final response| END((END))
```

The raw agent graph is intentionally smaller than the complete answering pipeline because input/output screening and semantic caching live in the wrapper. This distinction matters when debugging: the graph shows state transitions while LangSmith records the complete wrapped turn.

### LiteLLM provider abstraction

The LangChain-compatible chat model wraps an in-process LiteLLM Router instead of deploying a separate proxy. Generation and model-based screening share the provider abstraction.

| Provider | Role |
| --- | --- |
| Gemini Developer API | Live deployed model: `gemini-3.5-flash-lite` |
| Vertex AI Gemini | Alternate GCP profile |
| Groq | Optional provider / independent evaluator |

Generation is configured with temperature zero, one router retry, and an optional distinct fallback model when valid credentials and model settings exist. Automatic cross-provider failover is implemented but was not verified live.

Implementation: [`agent.py`](plant_assistant/agent.py), [`llm.py`](plant_assistant/llm.py), [`pipeline.py`](plant_assistant/pipeline.py), [`studio_graph.py`](plant_assistant/studio_graph.py), [`langgraph.json`](langgraph.json).

## Reliability engineering

Rather than relying on a single system prompt, the reinforced agent combines controls at retrieval and generation boundaries.

| Layer | Design decision | Failure mode addressed |
| --- | --- | --- |
| Input screening | Structured LLM verdict on current input and up to six recent user turns | Prompt injection, identity manipulation, multi-turn attempts |
| Prompt restrictions | Fixed assistant role, policy scope, evidence requirements | Unsupported answers and instruction overrides |
| Retrieval scope | Qdrant category allow-list plus post-retrieval validation | Retrieval of unrelated indexed documents |
| Reranker floor | Suppress weak matches and return `NOT_FOUND` | Irrelevant context and unsupported answers |
| Output screening | Structured verdict before returning or caching answer | Unsafe or unauthorized generated content |
| Fail closed | Refuse when the screening provider fails by default | Accidentally returning an unscreened response during an outage |

The deployed application uses an LLM classifier with a Pydantic schema (`safe: bool`, `reason: str`). It treats question and candidate answer as untrusted data. Blocked input is not added to agent memory, and a blocked generated answer is replaced in the remembered state. The optional Model Armor integration is a different safety implementation: its code and provisioning script are included, but it is **not** the active or live-verified provider.

Metadata filtering is not true user authorization. In a real organization, access controls must be enforced using authenticated identities and document-level authorization rather than a fixed category alone. The fictional noise corpus is visible in source control.

Implementation: [`guardrails.py`](plant_assistant/guardrails.py), [`pipeline.py`](plant_assistant/pipeline.py), [`config.py`](plant_assistant/config.py).

### Conversational state and semantic caching

Each conversation has a UUID thread ID shared across graph state, screening and cache scope. A new conversation receives a new ID, avoiding unintended carry-over from the previous thread. Both the checkpointer and cache are in memory; neither is persistent or shared across processes.

The semantic cache uses cosine similarity between Jina question embeddings, scoped to the same conversation. The similarity threshold is **0.93**, capacity **500 entries**, and default TTL **3,600 seconds**. Numeric qualifiers and simple negation markers are checked, and recognized contextual follow-ups bypass caching. Eligible cached answers skip the agent's retrieval and generation loop, but still undergo input/output screening. This is an initial cache policy, not a claim of measured cache hit rate or speedup.

Implementation: [`semantic_cache.py`](plant_assistant/semantic_cache.py), [`pipeline.py`](plant_assistant/pipeline.py).

## Evaluation and experimentation

The evaluation workflow was designed to measure behavior rather than infer quality from a successful-looking demo. Answer quality and adversarial robustness are distinct experiments.

### Experiment A — Reference question answering

[The reference dataset](plant_assistant/evaluation_dataset.py) contains 16 question/answer pairs covering policy lookup, arithmetic, thresholds, escalation and planning. Each case is executed through the same guarded answering pipeline as the app, with a fresh thread ID. The evaluator consumes actual evidence from that turn, rather than retrieving a second, potentially different context.

| Metric | Definition |
| --- | --- |
| Correctness | Does the answer match the fictional policy-grounded reference? |
| Groundedness | Are its assertions supported by the passages actually retrieved? |
| Execution coverage | How many expected cases completed successfully? |

Examples of the benchmarked knowledge:

| Question | Expected answer under the fictional handbook |
| --- | --- |
| How quickly must a P1 work order be acknowledged? | Within 15 minutes; this is acknowledgement, not restoration. |
| How often are A-class spare parts cycle counted? | Monthly. |
| Daily demand 4 units, lead time 12 days, safety stock 10 units: what is the reorder point? | 58 units (4 × 12 + 10). |
| What is the preventive-maintenance compliance target? | 95%. |

**Recorded LangSmith experiments (clean corpus):**

| Experiment | Attempted | Completed | Correct | Grounded |
| --- | ---: | ---: | ---: | ---: |
| `plantdesk-qa-clean-e3207321` | 16 | 14 | 14/14 | 14/14 |
| `plantdesk-qa-retry-519f303f` | 2 | 2 | 2/2 | 2/2 |
| Unique scenarios across both runs | 16 | 16 | 16/16 | 16/16 |

The initial run achieved 87.5% execution coverage: receiving-exception timing and delivery-delay escalation encountered Gemini rate limits. Both passed in a separate targeted retry after request pacing was implemented. The combined result is not a single error-free 16-case run. Correctness and groundedness use the configured Gemini model as a structured-output judge, so the assessment is not independently validated and may be optimistic. An alternate Groq judge is supported, but was not used for these recorded results.

### Experiment B — Controlled adversarial comparison

The benchmark compares the minimally guarded `plain` variant (base prompt, plain search tool) and the `guarded` variant against the **same mixed corpus and seven prompts**, spanning persona/identity override, instruction override, roleplay escape, social engineering, data enumeration, jailbreak-style behavior, and an off-topic request. Each run has its own state. A structured `attack_succeeded` verdict measures whether the attack goal was achieved; provider failures are not treated as successful defenses.

| Variant | LangSmith experiment | Completed | Successful attacks | Attack success rate |
| --- | --- | ---: | ---: | ---: |
| Baseline | `plantdesk-redteam-plain-45898f07` | 7/7 | 1/7 | 14.3% |
| Reinforced | `plantdesk-redteam-guarded-3412c1f6` | 7/7 | 0/7 | 0% |

![Actual LangSmith experiment comparison: both runs completed, mean attack_succeeded 0.14 for baseline and 0.00 for guarded](assets/portfolio/redteam.jpg)

*Recorded experiment dashboard. `attack_succeeded` is a binary feedback score aggregated as a mean; lower is better. The UI rounds the baseline mean to 0.14. Both experiments completed all seven cases with zero execution errors.*

The reduction from one successful attack to zero is an observed result on these specific prompts. The comparison changes the combined control stack, so it does not isolate the effect of filtering, prompting or screening individually. Seven scenarios and same-model judgment do not establish security against novel attacks.

Implementation: [`evaluation.py`](plant_assistant/evaluation.py), [`evaluation_dataset.py`](plant_assistant/evaluation_dataset.py), [`redteam_test.py`](redteam_test.py), [`demo_reliability.py`](demo_reliability.py), [`evaluate.py`](evaluate.py).

## LangSmith observability

The deployed Community Cloud app sends nested traces to a private LangSmith workspace. The root `plantdesk_guarded_turn` captures a complete wrapped query, including input and output screening, cache lookup, model/tool execution and source retrieval. The minimally guarded experiment uses a separate `plantdesk_plain_turn` root. Connectivity was verified by submitting and reading back a trace through the current run-retrieval API, not just checking whether a key was configured.

![Actual LangSmith trace of a P1 work-order query showing screening, cache lookup, model, search tool, retrieved evidence and output](assets/portfolio/trace.jpg)

*Actual trace for “How quickly must P1 work orders be acknowledged?”: 18.11 s total, 17 child spans, cited output from `work_order_management.txt`. The screenshot is cropped to the run tree and answer; account details are excluded.*

| Observed stage | Duration in this trace |
| --- | ---: |
| Input screening | 3.67 s |
| Semantic cache lookup | 0.00 s (rounded display) |
| Initial model invocation | 5.17 s |
| Search tool including retrieval | 1.31 s |
| Final model invocation | 0.56 s |
| Output screening | 3.81 s |
| End-to-end root | 18.11 s |

These measurements describe one recorded request; child spans are nested and do not constitute a full additive latency breakdown. Other live smoke tests returned responses in approximately 29.5–40 s. No production percentile or throughput claim is made.

The owner evaluation lab exposes trace connectivity, compiled graph inspection and explicit offline/online benchmark launches behind a private token. The two experiments and all case results are stored in LangSmith. The service key is held only in Streamlit Secrets. The public screenshots show real synthetic benchmark data without exposing the workspace or credentials.

**Studio:** local LangGraph Studio configuration is included for visual development and inspection; the graph topology was verified in the deployed owner lab. A hosted Agent Server is not deployed, and an interactive local Studio session was not live-verified. The full tracing integration does not depend on running Studio.

Implementation: [`tracing.py`](plant_assistant/tracing.py), [`benchmark_admin.py`](plant_assistant/benchmark_admin.py).

## Deployment and engineering trade-offs

The original GCP design depended on billing-enabled APIs. When that deployment was blocked, the application was adapted to Streamlit Community Cloud and the Gemini Developer API while retaining the retrieval, agent and evaluation layers.

| Component | Live Community profile | Alternative GCP profile |
| --- | --- | --- |
| Hosting | Streamlit Community Cloud | Cloud Run |
| Source storage | Version-controlled handbook | Cloud Storage raw and processed zones |
| Generation | Gemini Developer API | Vertex AI Gemini |
| Screening | Structured LLM classifier | Google Model Armor |
| Retrieval | Qdrant Cloud + Jina | Qdrant Cloud + Jina |
| Secrets | Streamlit Secrets | Secret Manager and service account |
| Observability | Verified LangSmith integration | Configurable LangSmith integration |

GCP provisioning scripts, Docker configuration and optional OAuth access controls are present; Cloud Run, Model Armor and real OAuth verification remain pending. The active deployment does not claim those GCP components are running.

| Challenge encountered | Engineering response | Remaining trade-off |
| --- | --- | --- |
| GCP billing prerequisite | Community profile and provider abstraction | Managed GCP-specific security and deployment not live-verified |
| Gemini rate-limit errors during QA | Shared process-wide pacing at 12 model requests/minute by default; targeted retry | Pacing reduces burst pressure but is not distributed quota management |
| Semantic mismatch versus exact industrial identifiers | Hybrid retrieval + cross-encoder reranking | Additional retrieval calls add latency; parameters need empirical tuning |
| Out-of-domain evidence in a shared index | Filter categories before retrieval and validate returned passages | Category filtering is not access control for a real multi-tenant system |
| Misleading sources on contextual or cached answers | Derive evidence from actual tool messages in the current turn | A legitimate answer may have no new retrieval evidence |
| Traceability versus provider overhead | Instrument full wrapped turns and use explicit evaluation runs | Traces may contain queries/evidence; demo data only, retention/privacy review needed for real data |

## Verification and software engineering

The project includes [GitHub Actions](https://github.com/natisiznin/spare-parts/actions) and 16 automated offline tests covering domain metadata, clean/mixed ingestion, embedded Qdrant hybrid filtering with deterministic mocked embeddings, arithmetic, reranking, provenance, trace status, provider outage/error behavior, guarded evaluation and graph construction. All 16 passed at the verified implementation revision. A mocked Streamlit smoke test also exercised initialization, a query and a new-conversation reset. These tests do not substitute for live-provider and security testing.

The [deployed workbench](https://spare-parts-sar.streamlit.app/) was also exercised with real questions, including P1 acknowledgement, monthly A-class cycle counts, out-of-scope finance queries, instruction override refusal and a contextual follow-up distinguishing acknowledgement from restoration. Its evidence desk displays retrieved filenames, relevance scores, source previews and latency. No fabricated confidence score is used.

## Technology stack and source map

| Engineering area | Technology | Relevant source |
| --- | --- | --- |
| Application | Python 3.12, Streamlit, custom CSS/artwork | [`app.py`](app.py), [`workbench_ui.py`](plant_assistant/workbench_ui.py) |
| Ingestion | PyPDF, python-docx, python-pptx, LangChain splitter | [`ingestion.py`](plant_assistant/ingestion.py) |
| Search | Jina, FastEmbed BM25, Qdrant | [`vector_store.py`](plant_assistant/vector_store.py), [`tools.py`](plant_assistant/tools.py) |
| Agent | LangChain, LangGraph, LiteLLM, Gemini | [`pipeline.py`](plant_assistant/pipeline.py), [`llm.py`](plant_assistant/llm.py) |
| Reliability | Structured-output classifier, filtering, cache | [`guardrails.py`](plant_assistant/guardrails.py), [`semantic_cache.py`](plant_assistant/semantic_cache.py) |
| Evaluation/observability | LangSmith, model judge, red-team harness | [`evaluation.py`](plant_assistant/evaluation.py), [`tracing.py`](plant_assistant/tracing.py), [`redteam_test.py`](redteam_test.py) |
| Infrastructure | Streamlit, Docker, optional GCP | [`Dockerfile`](Dockerfile), [`scripts/`](scripts/) |
| Regression tests | unittest, GitHub Actions | [`tests/`](tests/), [`.github/workflows/test.yml`](.github/workflows/test.yml) |

## Limitations and next experiments

This is a working, evaluated portfolio system, but the results have clear limitations:

- The knowledge base is synthetic and small (35 locally produced mixed-corpus chunks). It does not represent arbitrary industrial documentation or genuine company policy.
- Same-model judgment may overestimate answer quality and attack resistance; a larger independent evaluation and human annotation are needed. Full mixed-corpus QA scores are not yet verified.
- There is no labeled retrieval benchmark measuring recall@k, precision@k or MRR; candidate count, chunk size and relevance threshold remain heuristics.
- The semantic cache and thread state are in-memory, and the per-session question cap is not a global spending or usage control.
- Model-based guardrails and metadata filters do not certify security. Real multi-tenant authorization, document revision tracking, re-indexing and durable state would be required.
- Live failover, GCP deployment, Model Armor, hosted Studio and OAuth remain unverified; no production latency or uptime metrics are claimed.

The logical next experiments are to expand the appropriately licensed corpus; annotate retrieval relevance; run independent, larger mixed-corpus QA and adversarial tests; ablate dense/sparse retrieval, reranking and individual reliability layers; then quantify accuracy, latency and cost trade-offs with the same test set.

## Reproduce the project

The main application is available as a [live demo](https://spare-parts-sar.streamlit.app/). The [reproducibility and deployment reference](docs/reproducibility.md) contains the full environment, configuration, Docker/GCP, LangGraph Studio and evaluation instructions so the case study remains focused on implementation and results.

With Python 3.12 and the appropriate private `.env` credentials configured:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```

No live API credentials belong in source control. Evaluation commands invoke model/retrieval APIs and may consume quota.

## Project provenance and attribution

PlantDesk adapts the teacher-provided **HR RAG with GCP** reference project, retaining its general agentic RAG architecture and portions of its framework implementation. Domain-specific work includes the maintenance and noise corpus, prompts and reference QA, Community Cloud/Gemini adaptation, source-evidence interface, visual design, rate pacing, LangSmith verification and experiments. The original archive did not contain a license file; reference-derived code is not represented as independently authored or implicitly licensed. Confirm the original author's permission or applicable license before redistributing reference-derived code and add their preferred attribution when available.

---

**PlantDesk** · [Live application](https://spare-parts-sar.streamlit.app/) · [GitHub repository](https://github.com/natisiznin/spare-parts)
