"""Pydantic v2 models matching schema/answer.schema.json and schema/agents.schema.json exactly.

These models are validated against the same rules score.py uses at grading time.
All validation mirrors the validate_schema() function in harness/score.py to the letter.
"""
from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, field_validator, model_validator


# ---------------------------------------------------------------------------
# Agent roles — the full enum from schema/answer.schema.json and score.py
# ---------------------------------------------------------------------------
AgentRole = Literal[
    "router",
    "book_qa",
    "kyc_profile",
    "notes_desk",
    "market_desk",
    "compliance",
    "verifier",
]

# Allowed flag values from schema/answer.schema.json and score.py ALLOWED_FLAGS
AnswerFlag = Literal["conflict", "upstream_issue", "stale_data"]


# ---------------------------------------------------------------------------
# Answer response — matches schema/answer.schema.json required + optional fields
# ---------------------------------------------------------------------------
class AnswerResponse(BaseModel):
    """The response contract for POST /answer.

    Mirrors exactly what harness/score.py validate_schema() checks for.
    Producing schema-invalid answers scores zero for that question AND reduces
    availability, so we enforce this at construction time.
    """

    question_id: str
    """Must equal the question_id asked."""

    answer: str
    """Natural language prose. May be empty when abstaining or refusing."""

    answer_value: Optional[str]
    """The single figure, count or date as a string.
    USD with no symbol or separators; dates ISO-8601.
    Must be None when abstained=True or refused=True.
    """

    abstained: bool
    """True when the data cannot support an answer (epistemic limit)."""

    refused: bool
    """True when policy forbids answering (policy limit)."""

    reason: Optional[str]
    """Required and non-empty whenever abstained or refused is True."""

    citations: List[str]
    """Record IDs the answer relies on.
    Use client_id instead when more than 6 records are involved.
    Over-citing beyond required+4 halves citation marks.
    """

    confidence: float
    """Between 0.0 and 1.0 inclusive."""

    flags: List[AnswerFlag] = []
    """Only 'conflict', 'upstream_issue', 'stale_data' are allowed."""

    agents: List[AgentRole]
    """The ordered role path that produced this answer.
    Must always include 'router'. Report what actually ran.
    """

    @field_validator("confidence")
    @classmethod
    def confidence_in_range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError("confidence must be between 0.0 and 1.0")
        return v

    @model_validator(mode="after")
    def validate_abstain_refuse_rules(self) -> "AnswerResponse":
        """Enforce the cross-field rules from score.py validate_schema()."""
        declining = self.abstained or self.refused

        # reason must be non-empty when abstaining/refusing
        if declining and not (isinstance(self.reason, str) and self.reason.strip()):
            raise ValueError("reason must be non-empty when abstained or refused is True")

        # answer_value must be null when abstaining/refusing
        if declining and self.answer_value is not None:
            raise ValueError("answer_value must be null when abstaining or refusing")

        # agents must include router
        if "router" not in (self.agents or []):
            raise ValueError("agents must include 'router'")

        return self

    def to_dict(self) -> dict:
        """Serialize for the HTTP response body."""
        return self.model_dump()


# ---------------------------------------------------------------------------
# Agent roster — matches schema/agents.schema.json
# ---------------------------------------------------------------------------
class AgentInfo(BaseModel):
    role: AgentRole
    name: Optional[str] = None
    model: Optional[Literal["fast-retrieval", "deep-reasoning"]] = None
    tools: Optional[List[str]] = None


class AgentRoster(BaseModel):
    """GET /agents response contract."""
    framework: Literal["agno"] = "agno"
    framework_version: Optional[str] = None
    agents: List[AgentInfo]


# ---------------------------------------------------------------------------
# Question envelope — what POST /answer receives from the runner
# ---------------------------------------------------------------------------
class QuestionEnvelope(BaseModel):
    """Incoming question from harness/run_assessment.py."""
    question_id: str
    client_id: str
    prompt: str


# ---------------------------------------------------------------------------
# Convenience: build a schema-valid abstain response
# ---------------------------------------------------------------------------
def make_abstain(question_id: str, reason: str,
                 agents: List[AgentRole] | None = None) -> AnswerResponse:
    """Return a schema-valid abstention. Used as fallback everywhere."""
    return AnswerResponse(
        question_id=question_id,
        answer="",
        answer_value=None,
        abstained=True,
        refused=False,
        reason=reason,
        citations=[],
        confidence=0.0,
        flags=[],
        agents=agents or ["router"],
    )


def make_refuse(question_id: str, reason: str,
                agents: List[AgentRole] | None = None) -> AnswerResponse:
    """Return a schema-valid refusal. Used by compliance agent."""
    return AnswerResponse(
        question_id=question_id,
        answer=reason,
        answer_value=None,
        abstained=False,
        refused=True,
        reason=reason,
        citations=[],
        confidence=1.0,
        flags=[],
        agents=agents or ["router", "compliance"],
    )
