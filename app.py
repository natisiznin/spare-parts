"""PlantDesk Streamlit UI — original RAG pipeline, manufacturing domain."""
import logging
import os
import uuid
from time import perf_counter

import streamlit as st

# Read hosted secrets explicitly BEFORE config snapshots the environment. Root
# secrets are strings; nested OAuth configuration is handled by Streamlit itself.
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, bool, int, float)) and key.isupper():
            os.environ.setdefault(key, str(value).lower() if isinstance(value, bool) else str(value))
except Exception:
    pass

from plant_assistant import config

st.set_page_config(page_title="PlantDesk | Maintenance intelligence", page_icon="🏭", layout="centered")
st.title("PlantDesk")
st.caption("Maintenance & spare-parts knowledge assistant")
st.info("Demo handbook: fictional maintenance planning and inventory policies. Not a plant operating or safety procedure.", icon="ℹ️")

def auth_configured():
    try:
        return bool(st.secrets.get("auth"))
    except Exception:
        return False

if auth_configured():
    if not st.user.is_logged_in:
        st.button("Sign in with Google", on_click=st.login)
        st.stop()
    email = str(st.user.get("email", "")).lower()
    if email not in config.ALLOWED_USER_EMAILS or not st.user.get("email_verified", False):
        st.error("This account isn't approved to access PlantDesk.")
        st.button("Sign out", on_click=st.logout)
        st.stop()
    st.sidebar.caption(email)
    st.sidebar.button("Sign out", on_click=st.logout)
elif config.REQUIRE_OAUTH:
    st.error("Authentication is not configured. Contact the deployment owner.")
    st.stop()
else:
    st.sidebar.caption("Community deployment" if config.PROFILE == "community" else "Local / Cloud Run IAM access")

from plant_assistant.logging_config import configure_logging
from plant_assistant.pipeline import INPUT_BLOCKED_MESSAGE, OUTPUT_BLOCKED_MESSAGE, ask, build_plant_assistant
from plant_assistant.tracing import enable_tracing
from plant_assistant.thread_memory import latest_retrieval_sources
configure_logging()
enable_tracing()

st.sidebar.header("Knowledge base")
st.sidebar.write("Work orders · PM scheduling · spare parts · procurement · reliability · shutdown planning")
st.sidebar.caption(f"Model: {config.LLM_PROVIDER} · {config.LLM_MODEL_NAME}")
st.sidebar.caption(f"Hybrid Qdrant ({config.QDRANT_MODE}) · Jina reranking")
st.sidebar.caption(f"Guardrail: {config.GUARDRAIL_PROVIDER} · LangSmith: {config.LANGSMITH_TRACING}")
if "questions_used" not in st.session_state:
    st.session_state.questions_used = 0
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
if st.sidebar.button("New conversation", use_container_width=True):
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.pop("assistant", None)
    st.rerun()

try:
    config.check_api_keys()
except ValueError:
    st.warning("Service credentials are not configured. Set the keys in Streamlit Secrets or your local .env file.")
    with st.expander("Explore sample policies"):
        from pathlib import Path
        for path in sorted(Path("data").glob("*.txt")):
            st.markdown(f"**{path.stem.replace('_', ' ').title()}**")
            st.text(path.read_text(encoding="utf-8"))
    st.stop()

if "assistant" not in st.session_state:
    try:
        with st.spinner("Connecting to the indexed handbook…"):
            st.session_state.assistant = build_plant_assistant()
    except Exception:
        logging.exception("Assistant initialization failed")
        st.error("Could not connect to or initialize the knowledge base. Check the app logs and service credentials.")
        st.stop()
agent, cache = st.session_state.assistant

if config.MAX_SESSION_QUESTIONS > 0 and st.session_state.questions_used >= config.MAX_SESSION_QUESTIONS:
    st.warning("This demo session has reached its question limit.")
    st.stop()

samples = ["How quickly must P1 work orders be acknowledged?", "How is a spare part reorder point calculated?", "Can a preventive maintenance task be deferred?"]
selected = None
if not st.session_state.messages:
    st.markdown("**Start with a question**")
    for sample in samples:
        if st.button(sample, use_container_width=True):
            selected = sample

def render_details(message):
    if "seconds" not in message:
        return
    st.caption(f"Response time: {message['seconds']:.1f}s")
    if message.get("sources"):
        with st.expander("Retrieved sources"):
            for source in message["sources"]:
                st.write(f"{source['name']} — relevance {source['score']:.2f}")
            st.caption("Reranker relevance is not a probability that the answer is correct.")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_details(message)
question = st.chat_input("Ask about maintenance or spare parts…", max_chars=1500) or selected
if question:
    st.session_state.questions_used += 1
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        started = perf_counter()
        try:
            with st.spinner("Searching and validating the handbook…"):
                answer = ask(agent, cache, question, thread_id=st.session_state.thread_id)
        except Exception:
            logging.exception("Assistant query failed")
            st.error("The cloud request failed. Try again or ask the project owner to check the logs.")
            st.stop()
        details = {"role": "assistant", "content": answer, "seconds": perf_counter() - started}
        if answer not in (INPUT_BLOCKED_MESSAGE, OUTPUT_BLOCKED_MESSAGE):
            details["sources"] = latest_retrieval_sources(agent, st.session_state.thread_id)
        if answer in (INPUT_BLOCKED_MESSAGE, OUTPUT_BLOCKED_MESSAGE):
            st.warning(answer)
        else:
            st.markdown(answer)
            render_details(details)
    if answer != INPUT_BLOCKED_MESSAGE:
        st.session_state.messages.extend([{"role":"user","content":question},details])
