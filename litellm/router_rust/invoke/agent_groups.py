"""``litellm_agent/<group>`` deployments whose name behind the prefix is a group of the same router: an attempt on one
is routed into that group, as the one-deployment chat path in ``prompt_management`` does."""

from collections.abc import Collection, Mapping
from typing import Final

from litellm.integrations.litellm_agent.litellm_agent_model_resolver import (
    LITELLM_AGENT_PREFIX,
    routes_behind_the_agent_prefix,
)
from litellm.litellm_core_utils.core_helpers import without
from litellm.router_rust.invoke.endpoints import EndpointCore, Plan
from litellm.router_rust.invoke.shaping import as_dict

_ATTEMPT_ONLY_KEYS: Final = ("client", "caching", "timeout", "stream_timeout")


def group_behind_the_agent(
    core: EndpointCore, plan: Plan, kwargs: Mapping[str, object], visited: Collection[str]
) -> str | None:
    model: Final = kwargs.get("model")
    if (
        plan.kind not in ("chat", "text")
        or not isinstance(model, str)
        or not routes_behind_the_agent_prefix(model, kwargs.get("custom_llm_provider"), kwargs.get("use_litellm_proxy"))
    ):
        return None
    name: Final = model.removeprefix(LITELLM_AGENT_PREFIX)
    return name if name not in visited and core.group_deployments(model_name=name) else None


def request_into_the_group(
    group: str, kwargs: Mapping[str, object], request: Mapping[str, object], deployment: Mapping[str, object]
) -> Mapping[str, object]:
    """One try in ``group``: the agent's own walk keeps the retries and the fallbacks."""
    agent_params: Final = as_dict(deployment.get("litellm_params"))
    timeouts: Final = {
        "timeout": request.get("timeout") or request.get("request_timeout") or agent_params.get("timeout"),
        "stream_timeout": request.get("stream_timeout") or agent_params.get("stream_timeout"),
    }
    return {
        **without(kwargs, *_ATTEMPT_ONLY_KEYS),
        **{key: value for key, value in timeouts.items() if value is not None},
        "model": group,
        "num_retries": 0,
    }
