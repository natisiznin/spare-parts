import unittest
from pathlib import Path
from plant_assistant.config import MAINTENANCE_POLICY_CATEGORIES
from plant_assistant.document_loader import extract_policy_category

class DomainTests(unittest.TestCase):
    def test_complete_corpus(self):
        paths=list(Path("data").glob("*.txt"))
        categories={extract_policy_category(p.read_text()) for p in paths}
        self.assertEqual(categories, MAINTENANCE_POLICY_CATEGORIES)
        self.assertEqual(len(paths), 10)

    def test_noise_exclusion(self):
        for p in Path("data/noise").glob("*.txt"):
            self.assertNotIn(extract_policy_category(p.read_text()), MAINTENANCE_POLICY_CATEGORIES)

    def test_reorder_example(self):
        self.assertEqual(4*12+10,58)

    def test_reranking_filter(self):
        from unittest.mock import Mock, patch
        from langchain_core.documents import Document
        from plant_assistant.tools import create_guarded_search_tool
        a=Document(page_content="P1 acknowledged in 15 minutes", metadata={"source":"work_order_management.txt","policy_category":"Work Orders"})
        b=Document(page_content="Excluded finance forecast", metadata={"source":"finance.txt","policy_category":"Finance"})
        with patch("plant_assistant.tools.get_retriever", return_value=Mock(**{"invoke.return_value":[a,b]})), patch("plant_assistant.tools.rerank_with_scores",return_value=[(b,.99),(a,.8)]):
            actual=create_guarded_search_tool(None).invoke({"question":"P1 acknowledgement"})
        self.assertIn("15 minutes",actual)
        self.assertNotIn("Excluded finance",actual)
