"""Read-only tools exposed to the RepoPilot agent."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agents import function_tool

from .retrieval import HybridRetriever


@dataclass
class ToolContext:
    """Per-run capture of tool calls and evidence for observability / UI."""

    retriever: HybridRetriever
    repo: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)


LABEL_GUIDELINES = """\
Choose exactly one label:
- bug: existing functionality is broken or behaves incorrectly (crash, exception, regression,
  wrong result, performance defect, broken UI, etc.).
- feature: a request for new functionality or an enhancement to an existing capability.
- question: the reporter is asking for help, usage instructions, clarification or whether
  something is possible; they are not reporting a defect or requesting a new feature.

Tie-breakers:
- If the report mainly asks "how do I ...?" or "is it possible to ...?" => question.
- If it describes something not working as expected => bug.
- If it explicitly asks to add/support/improve functionality => feature.
"""


def build_tools(ctx: ToolContext) -> list[Any]:
    """Create tools bound to this run's retriever / repo context."""

    @function_tool
    def get_label_guidelines() -> str:
        """Return the definitions and tie-breakers for the bug / feature / question labels."""
        ctx.tool_calls.append(
            {"tool": "get_label_guidelines", "arguments": {}, "result_count": 1, "top_ids": []}
        )
        return LABEL_GUIDELINES

    @function_tool
    def search_similar_issues(
        query: str, top_k: int = 5, same_repo_only: bool = True
    ) -> str:
        """Search historical labeled issues that are similar to the new issue.

        Use a concise natural-language query describing the problem or request.
        The returned examples include their historical maintainer-assigned label.

        Args:
            query: Description of the new issue (e.g. title + key symptoms).
            top_k: Number of historical issues to return (1-8).
            same_repo_only: Prefer historical issues from the same repository when available.
        """
        top_k = max(1, min(int(top_k), 8))
        repo = ctx.repo if same_repo_only and ctx.repo else None
        results = ctx.retriever.search(query, top_k=top_k, repo=repo)
        if not results and repo:
            # Fallback for repos not represented in the training split.
            results = ctx.retriever.search(query, top_k=top_k, repo=None)
        for item in results:
            ctx.evidence.setdefault(item["issue_id"], item)
        ctx.tool_calls.append(
            {
                "tool": "search_similar_issues",
                "arguments": {
                    "query": query,
                    "top_k": top_k,
                    "same_repo_only": same_repo_only,
                },
                "result_count": len(results),
                "top_ids": [item["issue_id"] for item in results],
            }
        )
        # Return only what the model needs; keep token usage bounded.
        payload = [
            {
                "issue_id": item["issue_id"],
                "repo": item["repo"],
                "label": item["label"],
                "title": item["title"],
                "snippet": item["snippet"],
            }
            for item in results
        ]
        return json.dumps(payload, ensure_ascii=False)

    @function_tool
    def lookup_examples_by_label(
        label: str, query: str = "", top_k: int = 2, same_repo_only: bool = True
    ) -> str:
        """Look up a few historical issues that have a specific label.

        Useful when you want contrasting examples for one of bug / feature / question.

        Args:
            label: One of bug, feature, question.
            query: Optional text used to rank the examples by similarity.
            top_k: Number of examples to return (1-5).
            same_repo_only: Restrict examples to the current repository when available.
        """
        label = label.strip().lower()
        if label not in {"bug", "feature", "question"}:
            return json.dumps({"error": "label must be bug, feature or question"})
        top_k = max(1, min(int(top_k), 5))
        repo = ctx.repo if same_repo_only and ctx.repo else None
        results = ctx.retriever.by_label(label, query=query, top_k=top_k, repo=repo)
        if not results and repo:
            results = ctx.retriever.by_label(label, query=query, top_k=top_k, repo=None)
        for item in results:
            ctx.evidence.setdefault(item["issue_id"], item)
        ctx.tool_calls.append(
            {
                "tool": "lookup_examples_by_label",
                "arguments": {
                    "label": label,
                    "query": query,
                    "top_k": top_k,
                    "same_repo_only": same_repo_only,
                },
                "result_count": len(results),
                "top_ids": [item["issue_id"] for item in results],
            }
        )
        payload = [
            {
                "issue_id": item["issue_id"],
                "repo": item["repo"],
                "label": item["label"],
                "title": item["title"],
                "snippet": item["snippet"],
            }
            for item in results
        ]
        return json.dumps(payload, ensure_ascii=False)

    return [get_label_guidelines, search_similar_issues, lookup_examples_by_label]
