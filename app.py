"""PlantDesk — artistic maintenance knowledge workbench, with the original RAG pipeline."""
import html
import logging
import os
import uuid
from pathlib import Path
from time import perf_counter

import streamlit as st

# Hosted secrets must load before config snapshots the environment.
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, bool, int, float)) and key.isupper():
            os.environ.setdefault(key, str(value).lower() if isinstance(value, bool) else str(value))
except Exception:
    pass

from plant_assistant import config
from plant_assistant import workbench_ui as ui

st.set_page_config(page_title="PlantDesk | Maintenance archive", page_icon="🛠️",
                   layout="wide", initial_sidebar_state="expanded")
ui.apply_theme()

DATA_ROOT = Path(__file__).resolve().parent / "data"
DOCUMENTS = {p.name: p for p in sorted(DATA_ROOT.glob("*.txt"))}


def document_title(filename: str) -> str:
    return Path(filename).stem.replace("_", " ").title()


def auth_configured():
    try:
        return bool(st.secrets.get("auth"))
    except Exception:
        return False


with st.sidebar:
    ui.brand()
    if auth_configured():
        if not st.user.is_logged_in:
            st.button("Sign in with Google", on_click=st.login, use_container_width=True)
            st.stop()
        email = str(st.user.get("email", "")).lower()
        if email not in config.ALLOWED_USER_EMAILS or not st.user.get("email_verified", False):
            st.error("This account isn't approved to access PlantDesk.")
            st.button("Sign out", on_click=st.logout)
            st.stop()
        st.caption(email)
        st.button("Sign out", on_click=st.logout, use_container_width=True)
    elif config.REQUIRE_OAUTH:
        st.error("Authentication is not configured. Contact the deployment owner.")
        st.stop()

from plant_assistant.logging_config import configure_logging
from plant_assistant.pipeline import INPUT_BLOCKED_MESSAGE, OUTPUT_BLOCKED_MESSAGE, ask, build_plant_assistant
from plant_assistant.tracing import enable_tracing, tracing_status
from plant_assistant.thread_memory import latest_retrieval_sources

configure_logging()
enable_tracing()

st.session_state.setdefault("questions_used", 0)
st.session_state.setdefault("thread_id", str(uuid.uuid4()))
st.session_state.setdefault("messages", [])

with st.sidebar:
    if st.button("＋  New conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.pop("last_error", None)
        st.rerun()
    st.html('<div class="pd-sidebar-label">Archive index</div>')
    st.write("Work orders · PM scheduling · spare parts · procurement · reliability · shutdown planning")
    st.metric("Bundled handbook documents", len(DOCUMENTS))
    st.caption("Fictional training corpus. Browse the originals in the evidence panel.")
    st.divider()
    st.html('<div class="pd-sidebar-label">Retrieval configuration</div>')
    st.markdown("**Model**")
    st.caption(f"{config.LLM_PROVIDER} · {config.LLM_MODEL_NAME}")
    st.markdown("**Knowledge retrieval**")
    st.caption(f"Hybrid Qdrant ({config.QDRANT_MODE}) · Jina reranking")
    st.markdown("**Screening**")
    st.caption(config.GUARDRAIL_PROVIDER.replace("_", " ") + " · " +
               tracing_status())
    if tracing_status().startswith("LangSmith configured"):
        st.caption("Questions, model responses and retrieved evidence may be logged to the owner’s LangSmith workspace. Use fictional data only.")
    if config.MAX_SESSION_QUESTIONS > 0:
        st.divider()
        st.caption(f"Session usage: {st.session_state.questions_used}/{config.MAX_SESSION_QUESTIONS} questions")
        st.progress(min(1., st.session_state.questions_used / config.MAX_SESSION_QUESTIONS))

ui.hero()
from plant_assistant.benchmark_admin import render as render_benchmark_admin
render_benchmark_admin()
st.html('<div class="pd-band"><span><span class="pd-dot"></span><strong>Knowledge archive</strong> · fictional demonstration handbook</span>'
        '<span>Planning &amp; inventory only · not an operating procedure</span></div>')


def doc_preview(name):
    # Never load arbitrary paths or the deliberately excluded noise documents.
    if name in DOCUMENTS:
        with st.container(height=360, border=False):
            st.text(DOCUMENTS[name].read_text(encoding="utf-8"))
    else:
        st.caption("The original document is not bundled with this deployment.")


def render_evidence(message):
    if message is None:
        st.caption("Ask a question to see retrieved documents and relevance scores here.")
        return
    if message.get("blocked"):
        st.warning("Screening blocked the request or response. No evidence is displayed.")
        return
    st.metric("Response time", f"{message.get('seconds', 0):.1f} s")
    sources = message.get("sources") or []
    if not sources:
        st.caption("No new retrieved sources for this response. A refusal, cached answer or contextual reply may not need a fresh search.")
        return
    st.caption(f"{len(sources)} retrieved source{'s' if len(sources) != 1 else ''}")
    for source in sources:
        name = str(source["name"])
        score = float(source["score"])
        st.html('<div class="pd-source"><span>' + html.escape(document_title(name)) +
                '</span><strong>' + f"{score:.2f}" + '</strong></div>')
        st.progress(max(0., min(1., score)))
        st.caption(name)
        with st.expander("Inspect original"):
            doc_preview(name)
    st.html('<p class="pd-rule">Reranker relevance is a similarity signal, not a probability that the answer is correct.</p>')


def render_message(msg):
    avatar = ":material/person:" if msg["role"] == "user" else ":material/precision_manufacturing:"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg.get("blocked"):
            st.warning(msg["content"])
        else:
            st.markdown(msg["content"])
        if "seconds" in msg:
            sources = msg.get("sources", [])
            st.caption(f"{msg['seconds']:.1f}s · {len(sources)} retrieved source(s)")


# Initialise lazily, preserving the clean collection and guardrailed backend.
ready = False
try:
    config.check_api_keys()
except ValueError:
    st.warning("Service credentials are not configured. The handbook remains available in the library.")
else:
    if "assistant" not in st.session_state:
        try:
            with st.spinner("Connecting to the indexed handbook…"):
                st.session_state.assistant = build_plant_assistant()
        except Exception:
            logging.exception("Assistant initialization failed")
            st.error("Could not initialize the knowledge base. Check the app logs and service credentials.")
    ready = "assistant" in st.session_state

chat_col, evidence_col = st.columns([2.15, 1], gap="medium")
latest = next((msg for msg in reversed(st.session_state.messages)
               if msg["role"] == "assistant"), None)

with evidence_col:
    with st.container(border=True, key="evidence_panel"):
        ui.section("Evidence desk", "Sources")
        evidence, library = st.tabs(["Retrieved", "Handbook"])
        with evidence:
            render_evidence(latest)
        with library:
            if DOCUMENTS:
                picked = st.selectbox("Read a policy", list(DOCUMENTS), format_func=document_title, key="handbook_picker")
                st.caption("Full original bundled handbook document")
                doc_preview(picked)
            else:
                st.caption("No bundled handbook documents found.")

with chat_col:
    with st.container(border=True, key="conversation_panel"):
        ui.section("Ask the archive", "Conversation")
        cap_reached = config.MAX_SESSION_QUESTIONS > 0 and st.session_state.questions_used >= config.MAX_SESSION_QUESTIONS
        selected = None
        if not st.session_state.messages:
            st.markdown("**What do you need to know?**")
            st.caption("Start with a policy, calculation, or maintenance planning question.")
            samples = [
                ("P1 response time", "How quickly must P1 work orders be acknowledged?"),
                ("Calculate reorder point", "How is a spare part reorder point calculated?"),
                ("PM task deferrals", "Can a preventive maintenance task be deferred?"),
                ("A-class cycle counts", "How often are A-class spare parts cycle counted?"),
            ]
            # Actual prompts, not decorative dashboard buttons.
            for row in range(0, len(samples), 2):
                for cell, (label, sample) in zip(st.columns(2, gap="small"), samples[row:row + 2]):
                    with cell:
                        if st.button(label, help=sample, key=f"sample_{row}_{label}", disabled=not ready or cap_reached,
                                     use_container_width=True):
                            selected = sample
        for msg in st.session_state.messages:
            render_message(msg)
        if st.session_state.get("last_error"):
            st.error(st.session_state.pop("last_error"))
        if cap_reached:
            st.warning("This demo session has reached its question limit.")
        question = st.chat_input("Ask about maintenance or spare parts…", max_chars=1500,
                                 disabled=not ready or cap_reached) or selected
        if question and ready and not cap_reached:
            st.session_state.questions_used += 1
            agent, cache = st.session_state.assistant
            user_message = {"role": "user", "content": question}
            render_message(user_message)
            started = perf_counter()
            with st.chat_message("assistant", avatar=":material/precision_manufacturing:"):
                try:
                    with st.spinner("Retrieving, reasoning and screening…"):
                        answer = ask(agent, cache, question, thread_id=st.session_state.thread_id)
                except Exception:
                    logging.exception("Assistant query failed")
                    st.session_state.last_error = "The cloud request failed. Try again or ask the project owner to check the logs."
                    st.rerun()
            blocked = answer in (INPUT_BLOCKED_MESSAGE, OUTPUT_BLOCKED_MESSAGE)
            details = {"role": "assistant", "content": answer, "seconds": perf_counter() - started,
                       "blocked": blocked,
                       "sources": [] if blocked else latest_retrieval_sources(agent, st.session_state.thread_id)}
            # Chat history is presentation-only. The backend independently controls
            # what screened content can enter model memory.
            st.session_state.messages.extend([user_message, details])
            st.rerun()
