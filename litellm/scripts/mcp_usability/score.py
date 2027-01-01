"""Fold agent runs and surface checks into the Agent MCP Usability score (0 to 100)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Final

from mcp_usability.agent import TaskRun
from mcp_usability.surface import SurfaceReport

WEIGHTS: Final = {
    "task_success": 30,
    "first_tool_correct": 20,
    "first_args_valid": 15,
    "efficiency": 10,
    "surface": 25,
}


@dataclass(frozen=True)
class AgentStats:
    runs: int
    task_success: float
    first_tool_correct: float
    first_args_valid: float
    mean_tool_calls: float
    mean_retries: float
    mean_prompt_tokens: float
    mean_latency_s: float
    errors: int


def agent_stats(runs: Sequence[TaskRun]) -> AgentStats:
    count: Final = max(len(runs), 1)
    return AgentStats(
        runs=len(runs),
        task_success=sum(run.success for run in runs) / count,
        first_tool_correct=sum(run.first_tool_correct for run in runs) / count,
        first_args_valid=sum(run.first_args_valid for run in runs) / count,
        mean_tool_calls=sum(len(run.calls) for run in runs) / count,
        mean_retries=sum(run.retries for run in runs) / count,
        mean_prompt_tokens=sum(run.prompt_tokens for run in runs) / count,
        mean_latency_s=sum(run.latency_s for run in runs) / count,
        errors=sum(run.error is not None for run in runs),
    )


def _ratio(reference: float, measured: float) -> float:
    if measured <= 0:
        return 1.0
    return min(1.0, reference / measured)


def efficiency(arm: AgentStats, reference: AgentStats) -> float:
    return 0.5 * _ratio(reference.mean_tool_calls, arm.mean_tool_calls) + 0.5 * _ratio(
        reference.mean_prompt_tokens, arm.mean_prompt_tokens
    )


def components(arm: AgentStats | None, reference: AgentStats | None, surface: SurfaceReport) -> dict[str, float]:
    if arm is None or reference is None:
        return {"surface": surface.score}
    return {
        "task_success": arm.task_success,
        "first_tool_correct": arm.first_tool_correct,
        "first_args_valid": arm.first_args_valid,
        "efficiency": efficiency(arm, reference),
        "surface": surface.score,
    }


def usability_score(parts: dict[str, float]) -> float:
    weight: Final = sum(WEIGHTS[name] for name in parts)
    return round(100 * sum(WEIGHTS[name] * value for name, value in parts.items()) / weight, 1)


def surface_dict(surface: SurfaceReport) -> dict[str, object]:
    return {**asdict(surface), "metadata_score": surface.metadata_score, "score": surface.score}
