"""17 · pipeline — wire the components into ready-to-use agents, and the
ask() flow that drives them.

    ask()       input guardrail (13) -> semantic cache (14) -> agent (16)
                -> output guardrail (13) -> cache store.   The default path
                for app.py / main.py / demo_reliability.py.
    ask_plain() raw agent call, none of the above. evaluate.py + the
                red-team plain baseline only.

Ingestion (09) is separate — the builders connect to the Qdrant collection
it already built, and bootstrap it once only on a completely fresh setup.
"""

import logging
from threading import Lock
from langsmith import traceable

from plant_assistant import config, thread_memory
from plant_assistant.agent import create_maintenance_agent, create_reliability_agent
from plant_assistant.guardrails import check_input, check_output
from plant_assistant.llm import get_llm
from plant_assistant.semantic_cache import SemanticCache
from plant_assistant.tools import create_guarded_search_tool, create_search_tool
from plant_assistant.vector_store import collection_exists, load_vector_store

logger = logging.getLogger(__name__)
_bootstrap_lock = Lock()

INPUT_BLOCKED_MESSAGE = "I can't process that request — it was flagged by the input safety guardrail."
OUTPUT_BLOCKED_MESSAGE = "I can't share that answer as generated — it was flagged by the output safety guardrail."


# ── Builders ──────────────────────────────────────────────────────────────

def _bootstrap_collection(collection_name: str, ingest_fn) -> None:
    """First-run convenience: if the Qdrant collection isn't there yet,
    upload the corpus and ingest once. After that this is a no-op and
    startup is just a connect."""
    with _bootstrap_lock:
        if collection_exists(collection_name):
            return
        if not config.AUTO_INGEST:
            raise RuntimeError(f"Collection {collection_name!r} is not indexed. Run python ingest.py first.")
        logger.info("Collection '%s' not found — running first-time ingestion.", collection_name)
        if config.STORAGE_BACKEND == "gcs":
            from plant_assistant.ingestion import upload_corpus_to_gcs
            upload_corpus_to_gcs()
        ingest_fn()


def _build_guarded_assistant(collection_name: str, ingest_fn):
    """The secure stack: guarded search tool + RELIABILITY_SYSTEM_PROMPT +
    short-term memory + a semantic cache. Returns (agent, cache). ask() adds
    the input/output safety guardrails around this."""
    config.check_api_keys()
    _bootstrap_collection(collection_name, ingest_fn)

    vector_store = load_vector_store(collection_name)
    agent = create_reliability_agent(get_llm(), [create_guarded_search_tool(vector_store)])
    return agent, SemanticCache()


def build_plant_assistant():
    """The app's assistant — the guarded stack against the clean
    `maintenance_policies` collection. Returns (agent, cache); drive it with ask()."""
    from plant_assistant.ingestion import ingest_maintenance_policies

    return _build_guarded_assistant(config.QDRANT_COLLECTION_NAME, ingest_maintenance_policies)


def build_reliability_assistant():
    """The same guarded stack against the mixed Maintenance + noise
    `maintenance_policies_noisy_demo` collection — used by demo_reliability.py and
    redteam_test.py. Returns (agent, cache)."""
    from plant_assistant.ingestion import ingest_noisy_corpus

    return _build_guarded_assistant(config.QDRANT_NOISY_COLLECTION_NAME, ingest_noisy_corpus)


def build_plain_assistant(*, mixed: bool = False):
    """No guardrails at all: the plain search tool + the plain SYSTEM_PROMPT
    + memory. Kept ONLY as the red-team before/after baseline
    (redteam_test.py). Returns a bare agent; drive it with ask_plain()."""
    from plant_assistant.ingestion import ingest_maintenance_policies, ingest_noisy_corpus

    config.check_api_keys()
    collection = config.QDRANT_NOISY_COLLECTION_NAME if mixed else config.QDRANT_COLLECTION_NAME
    _bootstrap_collection(collection, ingest_noisy_corpus if mixed else ingest_maintenance_policies)

    vector_store = load_vector_store(collection)
    return create_maintenance_agent(get_llm(), [create_search_tool(vector_store)])


# ── Asking ────────────────────────────────────────────────────────────────

@traceable(name="plantdesk_plain_turn", process_inputs=lambda inputs: {k: v for k, v in inputs.items() if k not in {"agent", "cache", "diagnostics"}})
def ask_plain(agent, question: str, thread_id: str = "default-session") -> str:
    """Raw agent call — no safety guardrail, no cache. Used by evaluate.py
    (answer-quality measurement only) and the red-team plain baseline."""
    return thread_memory.invoke_agent(agent, question, thread_id).text


@traceable(name="plantdesk_guarded_turn", process_inputs=lambda inputs: {k: v for k, v in inputs.items() if k not in {"agent", "cache", "diagnostics"}})
def ask(agent, cache, question: str, thread_id: str = "default-session", *, diagnostics: dict | None = None) -> str:
    """Full secure flow: input safety guardrail (current turn + recent user
    history) -> semantic cache -> agent -> output safety guardrail -> cache
    store. Each layer logs a pass/block line.

    Same thread_id across calls means the agent remembers prior turns via
    the checkpointer — pass a different thread_id to start a fresh
    conversation (one per Streamlit session). A cache hit and an output
    block are both written into that memory so a follow-up still sees the
    turn, and a blocked answer never lingers in context."""
    if diagnostics is None:
        diagnostics = {}
    screen_text = thread_memory.input_text_for_screening(agent, question, thread_id)
    input_ok, input_reason = check_input(screen_text)
    diagnostics["input_screening"] = "provider_error" if input_reason.startswith("guardrail provider error") else ("pass" if input_ok else "block")
    logger.info("INPUT GUARDRAIL: %s (%s)", "pass" if input_ok else "block", input_reason)
    if not input_ok:
        # Deliberately not written to memory — the point is to keep the
        # blocked prompt out of the model's context entirely.
        return INPUT_BLOCKED_MESSAGE

    # Context-dependent follow-up questions cannot be answered from a bare-question cache.
    standalone = not question.lower().strip().startswith(("and ", "what about", "what if", "it ", "that ", "those ", "tell me more", "how about"))
    cached_answer = cache.lookup(question, scope=thread_id) if standalone else None
    diagnostics["cache_hit"] = cached_answer is not None
    if cached_answer is not None:
        cached_ok, cached_reason = check_output(cached_answer)
        diagnostics["output_screening"] = "provider_error" if cached_reason.startswith("guardrail provider error") else ("pass" if cached_ok else "block")
        if not cached_ok:
            return OUTPUT_BLOCKED_MESSAGE
        thread_memory.record_turn(agent, thread_id, question, cached_answer)
        return cached_answer

    message = thread_memory.invoke_agent(agent, question, thread_id)
    answer = message.text

    output_ok, output_reason = check_output(answer)
    diagnostics["output_screening"] = "provider_error" if output_reason.startswith("guardrail provider error") else ("pass" if output_ok else "block")
    logger.info("OUTPUT GUARDRAIL: %s (%s)", "pass" if output_ok else "block", output_reason)
    if not output_ok:
        thread_memory.overwrite_answer(agent, thread_id, message, OUTPUT_BLOCKED_MESSAGE)
        return OUTPUT_BLOCKED_MESSAGE

    if standalone:
        cache.store(question, answer, scope=thread_id)
    return answer


# Backwards-compatible alias — this flow was called ask_reliably() when it
# was reliability-only. The name stays so existing callers and traces don't
# break.
ask_reliably = ask
