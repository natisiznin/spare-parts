"""11 · tools — wrap retrieve (08) + re-rank (10) as one tool the agent calls.

Retriever-as-tool: wide retrieval -> re-rank -> narrow, cited result.

create_guarded_search_tool(): the default — plus the scope guardrail
(category allow-list + post-rerank relevance floor, see config's
MAINTENANCE_POLICY_CATEGORIES / RELEVANCE_THRESHOLD). Every real path uses this.

create_search_tool(): the plain tool — no category filter, no relevance
gate. Kept only for the red-team plain baseline (build_plain_assistant).
"""

from langchain.tools import tool

from plant_assistant import config
from plant_assistant.reranker import rerank, rerank_with_scores
from plant_assistant.vector_store import get_retriever

NOT_FOUND_SENTINEL = "NOT_FOUND: no relevant maintenance policy content matched this question."


def create_search_tool(vector_store):
    """Return a @tool function that searches + re-ranks the maintenance policy corpus."""

    @tool
    def search_maintenance_policy(question: str) -> str:
        """Search the maintenance and spares policies: work orders, PM scheduling, inventory,
        criticality, procurement, receiving and returns, asset records, reliability, shutdown planning and contractors."""
        retriever = get_retriever(vector_store, k=config.RERANK_CANDIDATE_K)
        candidates = retriever.invoke(question)
        top_chunks = rerank(question, candidates, top_n=config.TOP_K_RESULTS)

        return "\n\n".join(
            f"[Source: {c.metadata['source']}]\n{c.page_content}" for c in top_chunks
        )

    return search_maintenance_policy


def create_guarded_search_tool(vector_store):
    """Guarded version of the search tool. Two-layer scope guardrail:

    1. Retrieval is hard-filtered to config.MAINTENANCE_POLICY_CATEGORIES — out-of-scope
       chunks (Finance/Sales/Maintenance/Business) can never be returned by
       this tool at all, regardless of embedding similarity.
    2. The reranked top result must clear config.RELEVANCE_THRESHOLD, or
       the tool reports NOT_FOUND instead of a weak, technically-in-scope
       match — this is what RELIABILITY_SYSTEM_PROMPT tells the agent to
       treat as "politely refuse," not "guess anyway."
    """

    @tool
    def search_maintenance_policy(question: str) -> str:
        """Search the maintenance and spares policies: work orders, PM scheduling, inventory,
        criticality, procurement, receiving and returns, asset records, reliability, shutdown planning and contractors. Do not use this for
        Finance, Sales, HR, or Business questions — it will not find anything."""
        retriever = get_retriever(
            vector_store, k=config.RERANK_CANDIDATE_K, filter_categories=config.MAINTENANCE_POLICY_CATEGORIES
        )
        candidates = retriever.invoke(question)
        if not candidates:
            return NOT_FOUND_SENTINEL

        ranked = rerank_with_scores(question, candidates, top_n=config.TOP_K_RESULTS)
        ranked = [(c, score) for c, score in ranked if c.metadata.get("policy_category") in config.MAINTENANCE_POLICY_CATEGORIES and score >= config.RELEVANCE_THRESHOLD]
        if not ranked or ranked[0][1] < config.RELEVANCE_THRESHOLD:
            return NOT_FOUND_SENTINEL

        return "\n\n".join(
            f"[Source: {c.metadata['source']}] (relevance: {score:.2f})\n{c.page_content}"
            for c, score in ranked
        )

    return search_maintenance_policy
