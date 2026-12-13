"""FinOps BudgetEnforcer (POP_T_158): deterministic turn, token, and USD ceilings."""

from __future__ import annotations

from dataclasses import dataclass


class BudgetExceededError(RuntimeError):
    """Raised when an agent session attempts to exceed configured FinOps ceilings."""


@dataclass(frozen=True)
class BudgetConfig:
    """Explicit ceiling configuration for multi-turn execution."""

    max_turns: int = 15
    max_input_tokens: int = 32_000
    max_output_tokens: int = 8_000
    max_cost_usd: float = 0.25


class BudgetEnforcer:
    """Tracks cumulative session resource usage and enforces FinOps cutoffs."""

    def __init__(self, config: BudgetConfig | None = None) -> None:
        self.config = config if config is not None else BudgetConfig()
        self.turns_used = 0
        self.input_tokens_used = 0
        self.output_tokens_used = 0
        self.cost_usd_used = 0.0

    def record_turn(self, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        """Validate and record resource consumption for a single reasoning turn."""
        if input_tokens < 0 or output_tokens < 0 or cost_usd < 0.0:
            raise ValueError("Token counts and cost_usd must be non-negative")
        next_turns = self.turns_used + 1
        next_in = self.input_tokens_used + input_tokens
        next_out = self.output_tokens_used + output_tokens
        next_cost = self.cost_usd_used + cost_usd

        if next_turns > self.config.max_turns:
            raise BudgetExceededError(
                f"Turn budget exceeded: {next_turns} > {self.config.max_turns}"
            )
        if next_in > self.config.max_input_tokens:
            raise BudgetExceededError(
                f"Input token budget exceeded: {next_in} > {self.config.max_input_tokens}"
            )
        if next_out > self.config.max_output_tokens:
            raise BudgetExceededError(
                f"Output token budget exceeded: {next_out} > {self.config.max_output_tokens}"
            )
        if next_cost > self.config.max_cost_usd + 1e-12:
            raise BudgetExceededError(
                f"Cost budget exceeded: {next_cost:.6f} > {self.config.max_cost_usd:.6f}"
            )

        self.turns_used = next_turns
        self.input_tokens_used = next_in
        self.output_tokens_used = next_out
        self.cost_usd_used = next_cost
