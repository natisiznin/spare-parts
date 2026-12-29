"""Offline tests: real local Qdrant operations with deterministic test embeddings."""
import unittest
from unittest.mock import patch, Mock
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
from langchain_qdrant import SparseEmbeddings, SparseVector

from plant_assistant import config
from plant_assistant.ingestion import load_local_documents
from plant_assistant import vector_store as vs
from plant_assistant.llm import _provider_params
from plant_assistant.thread_memory import latest_retrieval_sources


class FakeDense(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]
    def embed_query(self, text):
        return [1., 0., 0.] if "spare" in text.lower() else [0., 1., 0.]


class FakeSparse(SparseEmbeddings):
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]
    def embed_query(self, text):
        return SparseVector(indices=[1] if "spare" in text.lower() else [2], values=[1.])


class CommunityTests(unittest.TestCase):
    def test_local_corpus(self):
        clean = load_local_documents()
        mixed = load_local_documents(include_noise=True)
        self.assertEqual(len(clean), 10)
        self.assertGreater(len(mixed), len(clean))
        self.assertTrue(all(d.metadata["policy_category"] in config.MAINTENANCE_POLICY_CATEGORIES for d in clean))

    def test_profile_does_not_require_gcp(self):
        with patch.multiple(config, PROFILE="community", STORAGE_BACKEND="local",
                            QDRANT_MODE="embedded", LLM_PROVIDER="groq", GUARDRAIL_PROVIDER="llm",
                            PROJECT_ID=None, GCS_BUCKET_NAME=None, QDRANT_URL=None, QDRANT_API_KEY=None,
                            JINA_API_KEY="test-jina", GROQ_API_KEY="test-groq"):
            config.check_api_keys()
            self.assertEqual(_provider_params("groq","openai/gpt-oss-20b")["model"],"groq/openai/gpt-oss-20b")
        with patch.multiple(config, PROFILE="community", STORAGE_BACKEND="local",
                            QDRANT_MODE="embedded", LLM_PROVIDER="groq", GUARDRAIL_PROVIDER="llm",
                            GROQ_API_KEY=None, JINA_API_KEY="test"):
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                config.check_api_keys()

    def test_embedded_qdrant_hybrid_filter(self):
        docs = [Document(page_content="spare reorder point", metadata={"source":"spares.txt","policy_category":"Spare Parts"}),
                Document(page_content="spare finance budget", metadata={"source":"finance.txt","policy_category":"Finance"})]
        vs._qdrant_client.cache_clear()
        try:
            with patch.object(config, "QDRANT_MODE", "embedded"), patch.object(vs, "get_embeddings_model", return_value=FakeDense()), patch.object(vs, "_sparse_embeddings", return_value=FakeSparse()):
                vs.build_vector_store(docs, collection_name="community-test")
                self.assertTrue(vs.collection_exists("community-test"))
                loaded = vs.load_vector_store("community-test")
                results = vs.get_retriever(loaded, k=2, filter_categories={"Spare Parts"}).invoke("spare")
                self.assertEqual([r.metadata["source"] for r in results], ["spares.txt"])
        finally:
            vs._qdrant_client.cache_clear()

    def test_provenance_current_turn_only(self):
        agent=Mock()
        messages=[HumanMessage(content="past"), ToolMessage(content="[Source: old.txt] (relevance: 0.99)", name="search_maintenance_policy", tool_call_id="1"),
                  HumanMessage(content="now"), ToolMessage(content="[Source: parts.txt] (relevance: 0.83)", name="search_maintenance_policy", tool_call_id="2"),
                  AIMessage(content="answer")]
        agent.get_state.return_value=Mock(values={"messages": messages})
        self.assertEqual(latest_retrieval_sources(agent,"test"),[{"name":"parts.txt","score":0.83}])
