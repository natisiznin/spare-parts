"""Owner-only benchmark console. The token lives exclusively in deployment secrets."""
import hmac
import json
import logging
import os
from threading import Lock

import streamlit as st


@st.cache_resource
def _benchmark_lock():
    return Lock()


def _summarize(result):
    rows = []
    for row in result:
        run = row["run"]
        feedback = row["evaluation_results"]["results"]
        rows.append({
            "question": (run.inputs or {}).get("question", ""),
            "answer": (run.outputs or {}).get("answer", ""),
            "latency_seconds": (run.outputs or {}).get("latency_seconds"),
            "error": bool(run.error),
            **{f.key: f.score for f in feedback if f.score is not None},
        })
    return {"experiment": result.experiment_name, "url": result.url, "rows": rows}


def _render_result(report):
    st.markdown(f'**{report["experiment"]}** · [Open experiment in LangSmith]({report["url"]})')
    rows = report["rows"]
    st.caption(f"{len(rows)} cases returned · {sum(r['error'] for r in rows)} execution errors")
    for key in ("correctness", "groundedness", "attack_succeeded"):
        scores = [float(r[key]) for r in rows if key in r and not r["error"]]
        if scores:
            st.metric(key.replace("_", " ").title(), f"{sum(scores):g}/{len(scores)}")
    st.dataframe(rows, use_container_width=True, hide_index=True)


def render():
    """Only enabled by a nontrivial BENCHMARK_ADMIN_TOKEN; never accepts API keys from visitors."""
    secret = os.getenv("BENCHMARK_ADMIN_TOKEN", "")
    if len(secret) < 24:
        return
    with st.sidebar:
        with st.expander("Owner · evaluation lab"):
            with st.form("benchmark_auth"):
                entered = st.text_input("Admin token", type="password")
                login = st.form_submit_button("Unlock evaluation")
            if login:
                st.session_state["benchmark_authorized"] = hmac.compare_digest(entered, secret)
                if not st.session_state["benchmark_authorized"]:
                    st.error("Invalid token.")
            if not st.session_state.get("benchmark_authorized"):
                return
            mode = st.selectbox("Suite", ["Tracing connectivity", "Inspect compiled graph", "16 QA · clean", "16 QA · mixed", "Retry selected QA cases", "7 attacks × 2 · mixed"])
            retry_questions = None
            if mode == "Retry selected QA cases":
                from plant_assistant.evaluation_dataset import TEST_CASES
                prior = st.session_state.get("benchmark_report", [])
                failed = {row["question"] for report in prior for row in report["rows"] if row["error"] or "correctness" not in row or "groundedness" not in row}
                known = [c["question"] for c in TEST_CASES]
                retry_questions = st.multiselect("Questions to retry", known, default=[q for q in known if q in failed])
                st.caption("Retry cases are recorded in a separate experiment; the original results remain unchanged.")
            st.caption("Live suites use your existing AI/API quota and send synthetic benchmark inputs, answers and evidence to your LangSmith workspace. Run one at a time.")
            run = st.button("Run selected suite", key="benchmark_run", disabled=mode == "Retry selected QA cases" and not retry_questions)
            if st.button("Lock evaluation"):
                st.session_state.pop("benchmark_authorized", None)
                st.session_state.pop("benchmark_report", None)
                st.session_state.pop("benchmark_graph", None)
                st.rerun()
            if run:
                lock = _benchmark_lock()
                if not lock.acquire(blocking=False):
                    st.warning("An evaluation is already running on this server.")
                else:
                    try:
                        from plant_assistant.tracing import check_langsmith_tracing
                        with st.spinner("Running selected suite; full experiments may take several minutes…"):
                            ok, message = check_langsmith_tracing()
                            if mode == "Inspect compiled graph":
                                from plant_assistant.pipeline import build_reliability_assistant
                                graph = build_reliability_assistant()[0].get_graph()
                                st.session_state["benchmark_graph"] = graph.draw_mermaid()
                            elif not ok:
                                st.error(message)
                            elif mode == "Tracing connectivity":
                                st.success(message)
                            else:
                                from plant_assistant.evaluation import run_evaluation, run_redteam
                                results = run_redteam() if mode.startswith("7 attacks") else {
                                    "quality": run_evaluation(mixed="mixed" in mode, questions=retry_questions)}
                                st.session_state["benchmark_report"] = [_summarize(r) for r in results.values()]
                    except Exception:
                        logging.exception("Evaluation console run failed")
                        st.error("Evaluation failed. Inspect server logs and LangSmith for partial traces.")
                    finally:
                        lock.release()
    if st.session_state.get("benchmark_authorized") and st.session_state.get("benchmark_graph"):
        with st.expander("Compiled LangGraph topology", expanded=True):
            st.code(st.session_state["benchmark_graph"], language="mermaid")
            st.caption("This is the actual compiled agent topology. Outer screening and cache spans appear in LangSmith, not the raw agent graph.")
    if st.session_state.get("benchmark_authorized") and st.session_state.get("benchmark_report"):
        with st.expander("Owner · last completed benchmark", expanded=True):
            for report in st.session_state["benchmark_report"]:
                _render_result(report)
            st.download_button("Download benchmark results", json.dumps(st.session_state["benchmark_report"], indent=2),
                               file_name="plantdesk-benchmark.json", mime="application/json")
