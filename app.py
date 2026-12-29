"""PlantDesk Streamlit UI — original RAG pipeline, manufacturing domain."""
import logging
import os
import uuid

import streamlit as st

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
    st.sidebar.caption("Local / Cloud Run IAM access")

from plant_assistant.logging_config import configure_logging
from plant_assistant.pipeline import INPUT_BLOCKED_MESSAGE, OUTPUT_BLOCKED_MESSAGE, ask, build_plant_assistant
from plant_assistant.tracing import enable_tracing
configure_logging()
enable_tracing()

st.sidebar.header("Knowledge base")
st.sidebar.write("Work orders · PM scheduling · spare parts · procurement · reliability · shutdown planning")
st.sidebar.caption(f"Guardrail: {config.GUARDRAIL_PROVIDER} · LangSmith: {config.LANGSMITH_TRACING}")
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
    st.warning("Cloud credentials are not configured. Set the variables in .env or deploy with Secret Manager.")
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
        st.error("Could not connect to the cloud knowledge base. Check ingestion and Cloud Run logs.")
        st.stop()
agent, cache = st.session_state.assistant

samples = ["How quickly must P1 work orders be acknowledged?", "How is a spare part reorder point calculated?", "Can a preventive maintenance task be deferred?"]
selected = None
if not st.session_state.messages:
    st.markdown("**Start with a question**")
    for sample in samples:
        if st.button(sample, use_container_width=True):
            selected = sample

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
question = st.chat_input("Ask about maintenance or spare parts…", max_chars=1500) or selected
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching and validating the handbook…"):
                answer = ask(agent, cache, question, thread_id=st.session_state.thread_id)
        except Exception:
            logging.exception("Assistant query failed")
            st.error("The cloud request failed. Try again or ask the project owner to check the logs.")
            st.stop()
        if answer in (INPUT_BLOCKED_MESSAGE, OUTPUT_BLOCKED_MESSAGE):
            st.warning(answer)
        else:
            st.markdown(answer)
    if answer != INPUT_BLOCKED_MESSAGE:
        st.session_state.messages.extend([{"role":"user","content":question},{"role":"assistant","content":answer}])
