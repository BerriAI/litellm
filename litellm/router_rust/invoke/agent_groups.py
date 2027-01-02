"""``litellm_agent/<group>`` deployments whose name behind the prefix is a group of the same router: an attempt on one
is routed into that group, as the one-deployment chat path in ``prompt_management`` does."""

from collections.abc import Collection, Mapping
from typing import Final

import litellm
from litellm.integrations.litellm_agent.litellm_agent_model_resolver import (
    LITELLM_AGENT_PREFIX,
    routes_behind_the_agent_prefix,
)
from litellm.litellm_core_utils.core_helpers import as_object_list, without
from litellm.router_rust.invoke.endpoints import EndpointCore, Plan
from litellm.router_rust.invoke.shaping import as_dict

# Routes checked live to answer a system prompt sent beside a raw prompt as a prompt of its own. Any other route is sent
# what it always was.
_RAW_PROMPT_PROVIDERS: Final = frozenset(
    {
        "apertis",
        "chutes",
        "featherless_ai",
        "fireworks_ai",
        "hosted_vllm",
        "hyperbolic",
        "llamafile",
        "nebius",
        "publicai",
        "synthetic",
        "tensormesh",
        "text-completion-openai",
        "together_ai",
        "wandb",
    }
)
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
        "disable_fallbacks": True,
    }


def _takes_a_raw_prompt(model: object, custom_llm_provider: object) -> bool:
    if not isinstance(model, str):
        return False
    try:
        name, provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None
        )
    except litellm.BadRequestError:
        return False
    if provider == "openai":
        return name not in litellm.open_ai_chat_completion_models
    return provider in _RAW_PROMPT_PROVIDERS


def with_system_prompt_in_the_raw_prompt(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    """A provider's own ``/v1/completions`` has no system message: one sent beside the prompt is answered as a prompt."""
    system_prompt: Final = kwargs.get("litellm_system_prompt") or None
    prompt: Final = kwargs.get("prompt")
    prompts: Final = (prompt,) if isinstance(prompt, str) else as_object_list(prompt) or ()
    if not isinstance(system_prompt, str) or not prompts or not all(isinstance(text, str) for text in prompts):
        return kwargs
    if not _takes_a_raw_prompt(kwargs.get("model"), kwargs.get("custom_llm_provider")):
        return kwargs
    led: Final = [f"{system_prompt.strip()}\n\n{text}" for text in prompts]
    return {**without(kwargs, "litellm_system_prompt"), "prompt": led[0] if isinstance(prompt, str) else led}
