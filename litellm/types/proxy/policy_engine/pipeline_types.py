"""
Pipeline type definitions for guardrail pipelines.

Pipelines define ordered, conditional execution of guardrails within a policy.
When a policy has a `pipeline`, its guardrails run in the defined step order
with configurable actions on pass/fail, rather than independently.
"""

from typing import Any, Final, Literal

from pydantic import ConfigDict, Field, field_validator

from litellm.types.llms.base import LiteLLMBaseModel

VALID_PIPELINE_ACTIONS: Final = {"allow", "block", "next", "modify_response"}
DETECT_ONLY_PIPELINE_ACTIONS: Final = frozenset({"allow", "next"})
VALID_PIPELINE_MODES: Final = frozenset({"pre_call", "post_call"})


class PipelineStep(LiteLLMBaseModel):
    """
    A single step in a guardrail pipeline.

    Each step runs a guardrail and takes an action based on pass, policy fail,
    or technical/API error (see pipeline executor outcome types).
    """

    guardrail: str = Field(description="Name of the guardrail to run.")
    on_fail: str = Field(
        default="block",
        description="Action when guardrail rejects content (policy intervention): next | block | allow | modify_response",
    )
    on_pass: str = Field(
        default="allow",
        description="Action when guardrail passes: next | block | allow | modify_response",
    )
    on_error: str | None = Field(
        default=None,
        description="Action when the guardrail raises a technical error (timeouts, "
        "unreachable provider, non-intervention HTTP errors). If omitted, uses on_fail.",
    )
    pass_data: bool = Field(
        default=False,
        description="Forward modified request data (e.g., PII-masked) to next step.",
    )
    modify_response_message: str | None = Field(
        default=None,
        description="Custom message for modify_response action.",
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("on_fail", "on_pass", "on_error")
    @classmethod
    def validate_action(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if v not in VALID_PIPELINE_ACTIONS:
            raise ValueError(f"Invalid action '{v}'. Must be one of: {sorted(VALID_PIPELINE_ACTIONS)}")
        return v


class GuardrailPipeline(LiteLLMBaseModel):
    """
    Defines ordered execution of guardrails with conditional actions.

    When present on a policy, the guardrails in `steps` are executed
    sequentially instead of independently.
    """

    mode: str = Field(description="Event hook: pre_call | post_call")
    steps: list[PipelineStep] = Field(
        description="Ordered list of pipeline steps. Must have at least 1 step.",
        min_length=1,
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        if v not in VALID_PIPELINE_MODES:
            raise ValueError(f"Invalid mode '{v}'. Must be one of: {sorted(VALID_PIPELINE_MODES)}")
        return v


class PipelineStepResult(LiteLLMBaseModel):
    """Result of executing a single pipeline step."""

    guardrail_name: str
    outcome: Literal["pass", "fail", "error", "skip"]
    action_taken: str
    modified_data: dict[str, object] | None = None
    error_detail: str | None = None
    duration_seconds: float | None = None


class PipelineExecutionResult(LiteLLMBaseModel):
    """Result of executing an entire pipeline."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    terminal_action: str  # block | allow | modify_response
    step_results: list[PipelineStepResult]
    modified_data: dict[str, Any] | None = None
    error_message: str | None = None
    modify_response_message: str | None = None
    original_exception: Exception | None = Field(default=None, exclude=True)
