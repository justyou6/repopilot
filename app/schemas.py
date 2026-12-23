"""Pydantic models shared by the API, the agent and the evaluation script."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Label = Literal["bug", "feature", "question"]


class IssueInput(BaseModel):
    repo: str = Field(default="", max_length=120, description="Repository, e.g. facebook/react")
    title: str = Field(min_length=1, max_length=500, description="Issue title")
    body: str = Field(default="", max_length=20_000, description="Issue body")


class TriageDecision(BaseModel):
    """Structured answer produced by the RepoPilot agent."""

    label: Label = Field(description="bug = defect; feature = new capability; question = usage/help question")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the label")
    reason: str = Field(max_length=1000, description="Short evidence-based explanation")
    missing_info: list[str] = Field(default_factory=list, max_length=5, description="Information needed from the reporter")
    suggested_reply: str = Field(default="", max_length=2500, description="Draft reply for human review; never auto-posted")
    evidence_issue_ids: list[str] = Field(default_factory=list, max_length=10, description="Historical issue IDs used as evidence")


class RetrievedIssue(BaseModel):
    issue_id: str
    repo: str
    label: str
    title: str
    snippet: str
    score: float
    created_at: str = ""


class ToolCallRecord(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_count: int = 0
    top_ids: list[str] = Field(default_factory=list)


class TriageResponse(BaseModel):
    decision: TriageDecision
    evidence: list[RetrievedIssue] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float
    security_flags: list[str] = Field(default_factory=list)
    model: str
    note: str = "MVP output is a suggestion for human review; no GitHub write was performed."
