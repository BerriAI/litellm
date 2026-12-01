from typing import Final, Literal

from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping

OpenAIStyleReasoningEffort = Literal["minimal", "low", "medium", "high"]


def reasoning_effort_from_thinking_budget(
    budget_tokens: int,
) -> OpenAIStyleReasoningEffort:
    """Bucket an Anthropic ``thinking.budget_tokens`` into an OpenAI-style
    ``reasoning_effort`` using the shared ``DEFAULT_REASONING_EFFORT_*_THINKING_BUDGET``
    thresholds, so every backend that translates a budget into an effort label
    reads the same numbers.
    """
    if budget_tokens >= DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET:
        return "high"
    if budget_tokens >= DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET:
        return "medium"
    if budget_tokens >= DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET:
        return "low"
    return "minimal"


def strongest_reasoning_effort_within_thinking_budget(thinking: object) -> str | None:
    fields: Final = as_str_mapping(thinking)
    budget: Final = fields.get("budget_tokens", 0) if fields is not None and fields.get("type") == "enabled" else None
    if not isinstance(budget, (int, float)) or isinstance(budget, bool):
        return None
    if budget >= DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET:
        return "max"
    if budget >= DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET:
        return "xhigh"
    return reasoning_effort_from_thinking_budget(int(budget))


def reasoning_effort_level(reasoning_effort: object) -> str | None:
    fields: Final = as_str_mapping(reasoning_effort)
    level: Final = fields.get("effort") if fields is not None else reasoning_effort
    return level if isinstance(level, str) and level else None
