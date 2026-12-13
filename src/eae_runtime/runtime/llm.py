"""ReasoningAdapter protocol and zero-cost DeterministicReplayLLM for offline CI."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from eae_runtime.runtime.approvals import ScalarArg
from eae_runtime.schemas.models import AccessContext

_CHUNK_HASH_RE = re.compile(r"\b([a-f0-9]{64})\b")


class ToolCallIntent(BaseModel):
    """Structured tool invocation intent proposed by a reasoning adapter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: str = Field(min_length=1)
    arguments: dict[str, ScalarArg] = Field(default_factory=dict)


class LLMDecision(BaseModel):
    """Single-turn decision emitted by a ReasoningAdapter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["tool_call", "final_answer"]
    tool_call: ToolCallIntent | None = None
    answer_text: str = ""
    cited_hashes: tuple[str, ...] = ()
    input_tokens: int = Field(default=120, ge=0)
    output_tokens: int = Field(default=40, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


class ReasoningAdapter(Protocol):
    """Protocol for deterministic replay or live routed LLM adapters (POP_T_158)."""

    def decide(
        self,
        session_id: str,
        user_message: str,
        ctx: AccessContext,
        working_context: str,
        turn_index: int,
    ) -> LLMDecision:
        """Produce the next action for the current session turn."""


class DeterministicReplayLLM:
    """Zero-cost deterministic reasoning adapter supporting scripted trajectories."""

    def __init__(self, scripted_decisions: Sequence[LLMDecision] | None = None) -> None:
        self._scripted = tuple(scripted_decisions) if scripted_decisions is not None else ()

    def decide(
        self,
        session_id: str,
        user_message: str,
        ctx: AccessContext,
        working_context: str,
        turn_index: int,
    ) -> LLMDecision:
        """Return scripted decision if provided; otherwise run safe default RAG synthesis."""
        if turn_index < len(self._scripted):
            return self._scripted[turn_index]

        if turn_index == 0:
            return LLMDecision(
                action="tool_call",
                tool_call=ToolCallIntent(
                    tool_name="search_knowledge_base",
                    arguments={"query": user_message, "top_k": 3},
                ),
                input_tokens=110,
                output_tokens=35,
                cost_usd=0.0,
            )

        hashes = tuple(dict.fromkeys(_CHUNK_HASH_RE.findall(working_context)))
        if not hashes:
            return LLMDecision(
                action="final_answer",
                answer_text=(
                    f"Insufficient authorized evidence for tenant '{ctx.tenant_id}' "
                    "to answer the request safely."
                ),
                cited_hashes=(),
                input_tokens=90,
                output_tokens=30,
                cost_usd=0.0,
            )

        return LLMDecision(
            action="final_answer",
            answer_text=(
                f"Synthesized grounded answer for session '{session_id}' "
                f"citing {len(hashes)} authorized chunk(s)."
            ),
            cited_hashes=hashes[:2],
            input_tokens=140,
            output_tokens=45,
            cost_usd=0.0,
        )
