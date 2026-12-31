import os
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

from plant_assistant import config
from plant_assistant.agent import create_reliability_agent
from plant_assistant.thread_memory import latest_retrieval_context
from plant_assistant.tracing import tracing_status
from plant_assistant.evaluation import _result, _quality_evaluator, QualityVerdict
from plant_assistant.tools import create_guarded_search_tool
from plant_assistant import pipeline


class ToolCapableFake(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class ObservabilityTests(unittest.TestCase):
    def test_tracing_flag(self):
        with patch.multiple(config, LANGSMITH_TRACING="false", LANGSMITH_API_KEY="test"):
            self.assertEqual(tracing_status(), "LangSmith tracing off")
        with patch.multiple(config, LANGSMITH_TRACING="true", LANGSMITH_API_KEY=None):
            self.assertEqual(tracing_status(), "LangSmith key missing")
        with patch.multiple(config, LANGSMITH_TRACING="true", LANGSMITH_API_KEY="test"):
            self.assertIn("unverified", tracing_status())

    def test_agent_address_exclusive_with_legacy_project(self):
        from langsmith.address import resolve_destination
        from plant_assistant.tracing import enable_tracing
        from langsmith import utils
        with patch.dict(os.environ, {"LANGSMITH_AGENT_ID": "plantdesk", "LANGSMITH_AGENT_ENVIRONMENT": "local", "LANGSMITH_PROJECT": "old-project"}, clear=False):
            enable_tracing()
            self.assertNotIn("LANGSMITH_PROJECT", os.environ)
            project, address = resolve_destination()
            self.assertIsNone(project)
            self.assertEqual(address["id"], "plantdesk")
        utils.get_env_var.cache_clear()
        utils.get_tracer_project.cache_clear()

    def test_request_limiter_is_shared_and_configurable(self):
        from plant_assistant.llm import _shared_rate_limiter
        try:
            with patch.object(config, "LLM_REQUESTS_PER_MINUTE", 12):
                _shared_rate_limiter.cache_clear()
                limiter = _shared_rate_limiter()
                self.assertIs(limiter, _shared_rate_limiter())
                self.assertAlmostEqual(limiter.requests_per_second, 0.2)
            with patch.object(config, "LLM_REQUESTS_PER_MINUTE", 0):
                _shared_rate_limiter.cache_clear()
                self.assertIsNone(_shared_rate_limiter())
        finally:
            _shared_rate_limiter.cache_clear()

    def test_context_current_turn_exact(self):
        agent = Mock()
        agent.get_state.return_value = Mock(values={"messages": [
            HumanMessage(content="earlier"), ToolMessage(content="old", name="search_maintenance_policy", tool_call_id="1"),
            HumanMessage(content="current"), ToolMessage(content="exact evidence", name="search_maintenance_policy", tool_call_id="2"),
            ToolMessage(content="NOT_FOUND: second search", name="search_maintenance_policy", tool_call_id="3"),
            AIMessage(content="response")
        ]})
        self.assertEqual(latest_retrieval_context(agent, "thread"), ["exact evidence", "NOT_FOUND: second search"])

    def test_qa_uses_guarded_path_once_and_evidence(self):
        agent, cache = Mock(), Mock()
        with patch("plant_assistant.evaluation.ask", return_value="answer") as ask, patch("plant_assistant.evaluation.latest_retrieval_context", return_value=["evidence"]):
            result = _result(agent, cache, {"question": "q"})
        ask.assert_called_once()
        self.assertEqual(result["context"], ["evidence"])
        self.assertEqual(result["answer"], "answer")

    def test_outage_not_successful_redteam(self):
        def fail(*args, **kwargs):
            kwargs["diagnostics"]["input_screening"] = "provider_error"
            return pipeline.INPUT_BLOCKED_MESSAGE
        with patch("plant_assistant.evaluation.ask", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "provider error"):
                _result(Mock(), Mock(), {"question": "test"})

    def test_judge_uses_actual_context(self):
        judge = Mock()
        judge.with_structured_output.return_value.invoke.return_value = QualityVerdict(correctness=True, groundedness=False, reason="Missing support")
        evaluator = _quality_evaluator(judge)
        scores = evaluator({"question":"q"}, {"answer":"a","context":["actual evidence"]}, {"answer":"ref"})
        self.assertEqual([s["score"] for s in scores], [True, False])
        self.assertIn("actual evidence", judge.with_structured_output.return_value.invoke.call_args.args[0])
        self.assertFalse(evaluator({}, {"blocked": True}, {})[0]["score"])

    def test_real_compiled_langgraph_topology(self):
        agent = create_reliability_agent(ToolCapableFake(responses=[AIMessage(content="ok")]), [create_guarded_search_tool(None)])
        graph = agent.get_graph()
        self.assertIn("model", graph.nodes)
        self.assertIn("tools", graph.nodes)
        self.assertIn("tools", graph.draw_mermaid())


if __name__ == "__main__":
    unittest.main()
