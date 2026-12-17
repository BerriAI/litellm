import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, cast  # noqa: TID251  # moved unchanged from litellm/main.py
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.constants import GEMINI_FILE_INSPECTION_KEYS
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.allowed_tools_tool_choice import is_allowed_tools_tool_choice
from litellm.litellm_core_utils.core_helpers import (
    allowed_openai_param_names,
    as_object_list,
    as_str_mapping,
    drops_unsupported_params,
)
from litellm.litellm_core_utils.get_llm_provider_logic import (
    get_llm_provider,
    resolve_model_and_provider_for_metadata,
)
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.get_supported_openai_params import get_supported_openai_params
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.model_param_helper import peek_reasoning_summary_aliases
from litellm.litellm_core_utils.prompt_templates.common_utils import is_whitespace_user_message
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field
from litellm.litellm_core_utils.reasoning_effort_capability import (
    DeploymentReasoningEffort,
    deployment_reasoning_effort_levels,
    model_group_from_metadata,
    reasoning_effort_needs_allowing,
    resolve_chat_reasoning,
)
from litellm.litellm_core_utils.tool_fields import drop_policy
from litellm.llms.azure_ai.chat.transformation import AzureAIGPT5Config, AzureAIStudioConfig
from litellm.llms.azure_ai.common_utils import (
    azure_ai_supports_native_responses,
    foundry_chat_rejects_function_tools_while_reasoning,
    is_foundry_project_agent,
)
from litellm.llms.openai.chat.gpt_reasoning_transformation import OpenAIGPT5Config
from litellm.llms.perplexity.responses.transformation import (
    is_perplexity_agent_api_model,
    perplexity_agent_api_tool_params,
)
from litellm.llms.vertex_ai.common_utils import VertexAIModelRoute, get_vertex_ai_model_route
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig
from litellm.llms.vertex_ai.responses.transformation import is_vertex_muse_model
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.anthropic import AnthropicThinkingParam
from litellm.types.llms.openai import ChatCompletionUserMessage, OpenAIWebSearchOptions
from litellm.types.utils import LlmProviders, ModelResponse
from litellm.utils import ProviderConfigManager, catalog_entry, get_model_info_helper, model_cost_registration_row

_OPENAI_DEFAULT_API_BASE: Final = "https://api.openai.com/v1"
_REASONING_OBJECT_KEYS: Final = ("reasoning_effort", "reasoning")
_SDK_MERGED_REASONING_KEYS: Final = ("reasoning",)
RESPONSES_ONLY_PROVIDERS: Final = frozenset({"chatgpt", "github_copilot"})
_GEMINI_GENERATION: Final = re.compile(r"^gemini-(\d+)(?:[.-]|$)")
_FIRST_GEMINI_GENERATION_ON_INTERACTIONS: Final = 4
ROUTABLE_MODES: Final = frozenset({"chat", "responses", "interactions"})
_INTERACTIONS_ELIGIBLE_PROVIDERS: Final = frozenset({"gemini", "vertex_ai", "vertex_ai_beta"})
_INTERACTIONS_ALLOWED_OPENAI_PARAMS: Final = (
    "store",
    "audio",
    "frequency_penalty",
    "presence_penalty",
    "logprobs",
    "top_logprobs",
    "previous_interaction_id",
    "continuation_token",
    "background",
    "environment",
    "response_json_schema",
    "response_schema",
    "generation_config",
    "cached_content",
    "video_metadata",
)
_VERTEX_BRIDGE_PARAM_KEYS: Final = (
    "vertex_credentials",
    "vertex_ai_credentials",
    "vertex_project",
    "vertex_ai_project",
    "vertex_location",
    "vertex_ai_location",
)
_OBJECT_SEQ: Final[TypeAdapter[Sequence[object]]] = TypeAdapter(Sequence[object])


def deployment_routing_mode(deployment_model_info: Mapping[str, object] | None, custom_llm_provider: str) -> str | None:
    """The mode a router deployment's own ``model_info`` pins its chat requests to, or ``None`` to defer
    to the shared cost-map row. Lets two deployments of one backend model route differently without
    either rewriting the shared row the SDK and the other deployments read."""
    if deployment_model_info is None or custom_llm_provider in RESPONSES_ONLY_PROVIDERS:
        return None
    mode: Final = deployment_model_info.get("mode")
    return mode if isinstance(mode, str) and mode in ROUTABLE_MODES else None


def keep_registered_mode(backend_key: str, shared_model_info: Mapping[str, object]) -> Mapping[str, object]:
    """A deployment's ``chat`` or ``responses`` pin routes only that deployment, so it never replaces the
    routing mode registered for its shared backend row, which the SDK and every sibling deployment route by,
    and no other mode replaces a registered ``responses`` mode either.

    A ``responses`` pin still marks a row that has no routing mode, since that is how a model missing from
    the cost map opts into the Responses API. A mode the row inherits from the built-in entry its registration
    falls back to counts as registered, since the first registration writes it whichever deployment that is. A ``chatgpt`` or ``github_copilot`` row takes any mode until it
    is ``responses``, since those providers read it by name to pick their endpoint. Elsewhere a ``chat`` pin
    never marks a row, so the outcome does not depend on which deployment registers first. A ``mode`` that
    is not a string names no mode, so it never reaches the row."""
    deployment_mode: Final = shared_model_info.get("mode")
    without_mode: Final = {key: value for key, value in shared_model_info.items() if key != "mode"}
    if not isinstance(deployment_mode, str):
        return without_mode
    registered_mode: Final = model_cost_registration_row(
        backend_key, shared_model_info.get("litellm_provider", "")
    ).get("mode")
    if registered_mode != "responses" and (
        deployment_mode not in ROUTABLE_MODES or backend_key.split("/", 1)[0] in RESPONSES_ONLY_PROVIDERS
    ):
        return shared_model_info
    if registered_mode is None and deployment_mode in ("chat", "interactions"):
        return without_mode
    if registered_mode is None:
        return shared_model_info
    return {**shared_model_info, "mode": registered_mode}


_OPENAI_API_HOST: Final = "api.openai.com"


def _is_openai_backed_api_base(api_base: str) -> bool:
    hostname: Final = urlsplit(api_base).hostname
    return hostname is not None and (hostname == _OPENAI_API_HOST or hostname.endswith(f".{_OPENAI_API_HOST}"))


def _resolve_openai_api_base(api_base: str | None) -> str:
    """Effective OpenAI base a chat request will hit: arg > global > env > default. The bridge gate
    and the ``_complete_custom_openai`` chat handler MUST resolve this identically, or a custom base
    set via ``litellm.api_base`` or ``OPENAI_BASE_URL``/``OPENAI_API_BASE`` is invisible to the gate,
    which then misreads it as the default OpenAI endpoint and bridges a request the backend can't serve."""
    return (
        api_base
        or litellm.api_base
        or get_secret_str("OPENAI_BASE_URL")
        or get_secret_str("OPENAI_API_BASE")
        or _OPENAI_DEFAULT_API_BASE
    )


def _mantle_responses_series_name(model: str) -> str | None:
    """The bare OpenAI series name of a Bedrock Mantle model that also serves the Responses API, or ``None``."""
    from litellm.llms.bedrock_mantle.common_utils import mantle_supports_responses, split_mantle_region_prefix

    if not mantle_supports_responses(model, litellm.model_cost):
        return None
    return split_mantle_region_prefix(model)[1].removeprefix("openai.")


def str_keyed_mapping(value: object) -> Mapping[str, object] | None:
    """A request field such as a deployment's ``model_info`` when it is a mapping, read without narrowing the
    caller's variable (``litellm.completion`` reuses ``model_info`` for pricing registration)."""
    if not isinstance(value, Mapping):
        return None
    return cast(  # cast-ok: isinstance only narrows to Mapping[Unknown, Unknown]; request JSON keys are str
        Mapping[str, object], value
    )


def _extra_body_reasoning_effort(
    nested_body: Mapping[str, object], *, reaches_openai: bool
) -> str | Mapping[str, object] | None:
    nested_effort: Final = nested_body.get("reasoning_effort")
    if isinstance(nested_effort, str):
        return nested_effort
    nested_object: Final = str_keyed_mapping(nested_effort)
    if nested_object is not None or not reaches_openai:
        return nested_object
    return str_keyed_mapping(nested_body.get("reasoning"))


def bridge_reasoning_effort(
    reasoning_effort: str | Mapping[str, object] | None,
    extra_body: object,
    *,
    custom_llm_provider: str,
    api_base: str | None,
) -> str | Mapping[str, object] | None:
    nested_body: Final = str_keyed_mapping(extra_body)
    if nested_body is None:
        return reasoning_effort
    reaches_openai: Final = _reaches_openai(custom_llm_provider, api_base)
    nested: Final = _extra_body_reasoning_effort(nested_body, reaches_openai=reaches_openai)
    return nested if nested is not None and (reasoning_effort is None or reaches_openai) else reasoning_effort


def _targets_openai_api(api_base: str | None) -> bool:
    resolved_api_base: Final = _resolve_openai_api_base(api_base).strip()
    return resolved_api_base == "" or _is_openai_backed_api_base(resolved_api_base)


def _catalog_candidates(name: str) -> tuple[str, ...]:
    """The catalog keys a model name can be listed under: itself, or for a fine-tune (``ft:<base>:<org>:...``)
    the fine-tune row of its base model and the base model."""
    bare: Final = name.removeprefix("openai/")
    parts: Final = bare.split(":")
    return (f"ft:{parts[1]}", parts[1]) if parts[0].casefold() == "ft" and len(parts) > 1 else (bare,)


def _catalog_rows(name: object) -> tuple[Mapping[str, object], ...]:
    """The loaded catalog's rows for the name, matched ignoring case as other catalog lookups are. A key a
    concurrent catalog refresh just added has no row in this snapshot and yields nothing."""
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    candidates: Final = _catalog_candidates(name) if isinstance(name, str) else ()
    keys: Final = (GetModelCostMap.loaded_model_cost_map_key(candidate) for candidate in candidates)
    rows: Final = (catalog.get(key) for key in keys if key is not None)
    return tuple(row for row in rows if row is not None)


def _is_another_providers_chat_only_row(row: Mapping[str, object]) -> bool:
    """True for a catalog row of a provider other than OpenAI whose ``supported_endpoints`` are declared and
    leave out ``/v1/responses``. OpenAI's models listed under Azure, Bedrock or a router either declare
    ``/v1/responses`` or declare nothing, and are not a match."""
    supported_endpoints: Final = row.get("supported_endpoints")
    return (
        row.get("litellm_provider") != LlmProviders.OPENAI.value
        and isinstance(supported_endpoints, Sequence)
        and not isinstance(supported_endpoints, str)
        and "/v1/responses" not in supported_endpoints
    )


def _is_another_providers_chat_only_model(model: str, deployment_model_info: Mapping[str, object] | None) -> bool:
    """True when the loaded catalog lists the model, or the deployment's ``base_model``, and every row it lists
    is another provider's with endpoints that leave out Responses. A name the catalog does not know is not a
    match."""
    rows: Final = _catalog_rows(model) + _catalog_rows((deployment_model_info or {}).get("base_model"))
    return bool(rows) and all(_is_another_providers_chat_only_row(row) for row in rows)


def openai_compatible_backend_is_pinned_to_chat(
    model: str,
    api_base: str | None,
    deployment_model_info: Mapping[str, object] | None,
    shared_model_info: Mapping[str, object],
) -> bool:
    """True when an ``openai/`` deployment serving another provider's model pins ``model_info.mode: chat`` and
    its backend serves chat completions, so a route that only OpenAI's models need must leave it on chat.

    The deployment serves another provider's model when it targets a host other than OpenAI's and the catalog
    lists its model, or its ``base_model``, under another provider with endpoints that leave out Responses. An
    OpenAI model reached through a gateway host, under OpenAI's name or another provider's, and a custom name
    the catalog does not know, keep the route OpenAI's models need."""
    return (
        "responses/" not in model
        and not _targets_openai_api(api_base)
        and _is_another_providers_chat_only_model(model, deployment_model_info)
        and deployment_routing_mode(deployment_model_info, "openai") == "chat"
        and backend_serves_chat_completions(shared_model_info)
    )


def _reaches_openai(custom_llm_provider: str, api_base: str | None) -> bool:
    return custom_llm_provider == "openai" and _targets_openai_api(api_base)


def is_openai_compatible_backend(custom_llm_provider: str, api_base: str | None) -> bool:
    return custom_llm_provider == "openai" and not _targets_openai_api(api_base)


_AZURE_CHAT_PROVIDERS: Final = frozenset({LlmProviders.AZURE.value, LlmProviders.AZURE_AI.value})


def _checks_chat_reasoning_object(custom_llm_provider: str, api_base: str | None) -> bool:
    return custom_llm_provider in _AZURE_CHAT_PROVIDERS or _reaches_openai(custom_llm_provider, api_base)


def _chat_refuses_effort_level(model: str, level: str) -> bool:
    if "reasoning_effort" not in (get_supported_openai_params(model=model, custom_llm_provider="openai") or ()):
        return True
    return OpenAIGPT5Config.is_model_gpt_5_model(model) and OpenAIGPT5Config.refuses_reasoning_effort_level(
        model, level
    )


def _without_refused_effort(
    reasoning: Mapping[str, object],
    *,
    model: str,
    deployment_model_info: Mapping[str, object] | None,
    refuses_level: Callable[[str, str], bool],
) -> Mapping[str, object]:
    effort: Final = reasoning.get("effort")
    if (
        not isinstance(effort, str)
        or effort in (deployment_reasoning_effort_levels(deployment_model_info) or ())
        or not refuses_level(model.removeprefix("responses/"), effort)
    ):
        return reasoning
    return {key: value for key, value in reasoning.items() if key != "effort"}


@dataclass(frozen=True, slots=True)
class _OpenAIReasoningJudge:
    model: str
    base_model: str | None
    api_base: str | None
    deployment_model_info: Mapping[str, object] | None

    def accepted(self, requested: Mapping[str, object], additional_drop_params: object) -> Mapping[str, object] | None:
        from litellm.responses.utils import bridge_reasoning

        return str_keyed_mapping(
            bridge_reasoning(
                requested=requested,
                effort_kept=True,
                summary_alias=None,
                model=self.model,
                base_model=self.base_model,
                custom_llm_provider="openai",
                api_base=self.api_base,
                deployment_model_info=self.deployment_model_info,
                drop_params=True,
                additional_drop_params=additional_drop_params,
            )
        )

    def _with_effort_checked(self, nested: Mapping[str, object]) -> Mapping[str, object]:
        return _without_refused_effort(
            nested,
            model=self.model,
            deployment_model_info=self.deployment_model_info,
            refuses_level=OpenAIGPT5Config.row_disables_reasoning_effort_level,
        )

    def cleaned(self, body: Mapping[str, object], keys: Sequence[str] = _REASONING_OBJECT_KEYS) -> Mapping[str, object]:
        judged: Final = {
            key: self.accepted(self._with_effort_checked(nested), additional_drop_params=None)
            for key in keys
            if (nested := str_keyed_mapping(body.get(key))) is not None
        }
        return {
            **{key: value for key, value in body.items() if key not in judged},
            **{key: value for key, value in judged.items() if value is not None},
        }


def drop_refused_extra_body_reasoning(
    params: Mapping[str, object],
    *,
    model: str,
    base_model: str | None,
    custom_llm_provider: str,
    api_base: str | None,
    deployment_model_info: Mapping[str, object] | None,
    drop_params: bool,
) -> Mapping[str, object]:
    if not drop_params or not _reaches_openai(custom_llm_provider, api_base):
        return params
    judge: Final = _OpenAIReasoningJudge(model, base_model, api_base, deployment_model_info)
    sdk_merged: Final = judge.cleaned(params, keys=_SDK_MERGED_REASONING_KEYS)
    extra_body: Final = str_keyed_mapping(params.get("extra_body"))
    return sdk_merged if extra_body is None else {**sdk_merged, "extra_body": judge.cleaned(extra_body)}


def drop_refused_forwarded_reasoning(forwarded_kwargs: Mapping[str, object], *, model: str) -> Mapping[str, object]:
    requested_api_base: Final = forwarded_kwargs.get("api_base")
    api_base: Final = requested_api_base if isinstance(requested_api_base, str) else None
    if (
        forwarded_kwargs.get("custom_llm_provider") != "openai"
        or not _targets_openai_api(api_base)
        or not drops_unsupported_params(forwarded_kwargs.get("drop_params"))
    ):
        return forwarded_kwargs
    base_model: Final = forwarded_kwargs.get("base_model")
    judge: Final = _OpenAIReasoningJudge(
        model=model.removeprefix("openai/"),
        base_model=base_model if isinstance(base_model, str) else None,
        api_base=api_base,
        deployment_model_info=str_keyed_mapping(forwarded_kwargs.get("model_info")),
    )
    requested: Final = str_keyed_mapping(forwarded_kwargs.get("reasoning_effort"))
    additional_drop_params: Final = forwarded_kwargs.get("additional_drop_params")
    extra_body: Final = str_keyed_mapping(forwarded_kwargs.get("extra_body"))
    return {
        **judge.cleaned(forwarded_kwargs, keys=_SDK_MERGED_REASONING_KEYS),
        **({} if requested is None else {"reasoning_effort": judge.accepted(requested, additional_drop_params)}),
        **({} if extra_body is None else {"extra_body": _with_responses_reasoning(judge.cleaned(extra_body))}),
    }


def _with_responses_reasoning(extra_body: Mapping[str, object]) -> Mapping[str, object]:
    effort_object: Final = str_keyed_mapping(extra_body.get("reasoning_effort"))
    if effort_object is None:
        return extra_body
    kept: Final = {key: value for key, value in extra_body.items() if key != "reasoning_effort"}
    return kept if str_keyed_mapping(kept.get("reasoning")) is not None else {**kept, "reasoning": effort_object}


def _with_chat_extra_body_effort(
    optional_params: dict[str, object],  # mutable-ok: the provider handlers write to this dict and logging shares it
    *,
    model: str,
    deployment_model_info: Mapping[str, object] | None,
) -> dict[str, object]:  # mutable-ok: the provider handlers write to this dict and logging shares it
    extra_body: Final = str_keyed_mapping(optional_params.get("extra_body"))
    objects: Final = (
        ()
        if extra_body is None
        else tuple(
            nested for key in _REASONING_OBJECT_KEYS if (nested := str_keyed_mapping(extra_body.get(key))) is not None
        )
    )
    if extra_body is None or not objects:
        return optional_params
    kept: Final = {
        key: value
        for key, value in extra_body.items()
        if key not in _REASONING_OBJECT_KEYS or str_keyed_mapping(value) is None
    }
    effort: Final = _without_refused_effort(
        objects[0],
        model=model,
        deployment_model_info=deployment_model_info,
        refuses_level=_chat_refuses_effort_level,
    ).get("effort")
    return {
        **optional_params,
        "extra_body": (
            kept if "reasoning_effort" in kept or not isinstance(effort, str) else {**kept, "reasoning_effort": effort}
        ),
    }


def _collapse_loses_fields(sent: object) -> bool:
    sent_object: Final = str_keyed_mapping(sent)
    return sent_object is not None and any(key != "effort" and value is not None for key, value in sent_object.items())


def settle_chat_reasoning_effort(
    optional_params: dict[str, object],  # mutable-ok: the provider handlers write to this dict and logging shares it
    *,
    requested: object,
    model: str,
    base_model: str | None,
    custom_llm_provider: str,
    api_base: str | None,
    deployment_model_info: Mapping[str, object] | None,
    drop_params: bool,
    additional_drop_params: object,
) -> dict[str, object]:  # mutable-ok: the provider handlers write to this dict and logging shares it
    chat_params: Final = (
        _with_chat_extra_body_effort(optional_params, model=model, deployment_model_info=deployment_model_info)
        if drop_params and _reaches_openai(custom_llm_provider, api_base)
        else optional_params
    )
    reasoning_object: Final = str_keyed_mapping(requested)
    if (
        reasoning_object is None
        or "reasoning_effort" not in chat_params
        or not _checks_chat_reasoning_object(custom_llm_provider, api_base)
    ):
        return chat_params

    from litellm.responses.utils import (
        RefusedReasoningFields,
        chat_reasoning_effort,
        raise_refused_reasoning_fields,
    )

    effort: Final = chat_reasoning_effort(
        requested=reasoning_object,
        model=model,
        base_model=base_model,
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
        deployment_model_info=deployment_model_info,
        drop_params=drop_params,
        additional_drop_params=additional_drop_params,
    )
    if isinstance(effort, RefusedReasoningFields):
        raise_refused_reasoning_fields(effort, model, custom_llm_provider)
    if effort is not None and (drop_params or not _collapse_loses_fields(chat_params["reasoning_effort"])):
        return {**chat_params, "reasoning_effort": effort}
    if not drop_params:
        return chat_params
    return {key: value for key, value in chat_params.items() if key != "reasoning_effort"}


def backend_serves_chat_completions(shared_model_info: Mapping[str, object]) -> bool:
    """Whether the shared cost-map row lets a deployment pin ``mode: chat``. Responses-only backends
    (``gpt-5.1-codex``, ``o3-pro``, ``gpt-5.4-pro``) list only ``/v1/responses`` and must stay bridged, and
    a ``responses`` row with no ``supported_endpoints`` (regional Azure codex and pro, Databricks codex) is
    read the same way."""
    supported_endpoints: Final = shared_model_info.get("supported_endpoints")
    if not isinstance(supported_endpoints, Sequence) or isinstance(supported_endpoints, str):
        return shared_model_info.get("mode") != "responses"
    return "/v1/chat/completions" in supported_endpoints


def chat_target_accepts_reasoning_summary(model: str, custom_llm_provider: str | None) -> bool:
    try:
        local_model, provider, _, _ = get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)
        chat_config: Final = ProviderConfigManager.get_provider_chat_config(
            model=local_model, provider=LlmProviders(provider)
        )
    except Exception as e:  # noqa: BLE001  # a capability probe must never fail the request it probes for
        verbose_logger.debug("chat target reasoning summary check failed: %s", e)
        return False
    return chat_config is not None and chat_config.accepts_reasoning_summary_in_reasoning_effort


def _chat_gate_refuses_reasoning_effort_none(model: str, custom_llm_provider: str) -> bool:
    match custom_llm_provider:
        case "azure":
            return litellm.AzureOpenAIGPT5Config.refuses_reasoning_effort_level(model, "none")
        case "azure_ai":
            return AzureAIGPT5Config.refuses_reasoning_effort_level(model, "none")
        case _:
            return OpenAIGPT5Config.refuses_reasoning_effort_level(model, "none")


def serves_only_responses(model: str, custom_llm_provider: str) -> bool:
    return custom_llm_provider == LlmProviders.VERTEX_AI.value and is_vertex_muse_model(model)


def responses_api_bridge_check(
    model: str,
    custom_llm_provider: str,
    web_search_options: OpenAIWebSearchOptions | None = None,
    tools: Sequence[Mapping[str, object]] | None = None,
    reasoning_effort: str | Mapping[str, object] | None = None,
    reasoning_summary: object | None = None,
    api_base: str | None = None,
    deployment_model_info: Mapping[str, object] | None = None,
    base_model: str | None = None,
    model_is_provider_local: bool = False,
) -> tuple[dict[str, object], str]:
    """``model_is_provider_local`` says the provider prefix is already stripped, which lets a Perplexity id be told
    apart by its shape alone, where ``perplexity/sonar`` is an Agent API model and ``sonar`` a chat one."""
    model_info: dict[str, object] = {}

    # Global flag: route ALL OpenAI chat completions through Responses API.
    # Returns early with minimal model_info; callers only inspect the "mode" key.
    if litellm.route_all_chat_openai_to_responses and custom_llm_provider == "openai":
        model = model.replace("responses/", "")
        model_info["mode"] = "responses"
        return model_info, model

    try:
        model_info = cast(
            dict[str, object],
            get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider, catalog_only=True),
        )
    except Exception as e:
        verbose_logger.debug("Error getting model info: %s", e)

    explicit_responses_prefix: Final = model.startswith("responses/")
    pinned_mode: Final = (
        None if explicit_responses_prefix else deployment_routing_mode(deployment_model_info, custom_llm_provider)
    )
    if custom_llm_provider == LlmProviders.CHATGPT or explicit_responses_prefix or pinned_mode == "responses":
        model = model.replace("responses/", "")
        model_info["mode"] = "responses"
    elif pinned_mode == "chat" and backend_serves_chat_completions(model_info):
        model_info["mode"] = "chat"

    is_perplexity_agent_api_id: Final = (
        model_is_provider_local
        and custom_llm_provider == LlmProviders.PERPLEXITY.value
        and is_perplexity_agent_api_model(model)
    )
    if is_perplexity_agent_api_id and pinned_mode != "chat":
        model_info["mode"] = "responses"

    if custom_llm_provider == LlmProviders.AZURE_AI.value and is_foundry_project_agent(model):
        model_info["mode"] = "responses"

    if serves_only_responses(model, custom_llm_provider):
        model_info["mode"] = "responses"

    if web_search_options is not None and custom_llm_provider == "xai":
        model_info["mode"] = "responses"
        model = model.replace("responses/", "")

    # Function tools with explicit active reasoning bridge on GPT-5.4+. With effort unset,
    # OpenAI/Azure and Responses-capable Mantle endpoints bridge only GPT-5.6+ whose map
    # default is not "none". Custom OpenAI-compatible endpoints keep unset effort on chat.
    # Foundry uses its separate measured boundaries. Custom-only tools remain chat-native;
    # reasoning summaries and tool_search retain their independent Responses requirements.
    has_function_tool: Final = any(
        (
            tool.get("type") == "function" and (isinstance(tool.get("function"), dict) or "name" in tool)
            if isinstance(tool, dict)
            else getattr(tool, "type", None) == "function"
        )
        for tool in (tools or ())
    )
    carries_tool_search: Final = any(
        (tool.get("type") if isinstance(tool, dict) else getattr(tool, "type", None)) == "tool_search"
        for tool in (tools or ())
    )
    series_model: Final = (
        AzureAIStudioConfig.gpt_5_base_model(model, base_model) or model
        if custom_llm_provider == LlmProviders.AZURE_AI.value
        else model
    )
    requested_effort: Final = reasoning_effort.get("effort") if isinstance(reasoning_effort, dict) else reasoning_effort
    requested_summary: Final = reasoning_effort.get("summary") if isinstance(reasoning_effort, dict) else None
    reasoning_active: Final = (
        requested_effort != "none"
        or requested_summary is not None
        or _chat_gate_refuses_reasoning_effort_none(series_model, custom_llm_provider)
    )
    # The reasoning+tools constraint is enforced by the real OpenAI backend behind any api.openai.com
    # host (the default URL or a PrivateLink hostname such as <region>.privatelink.api.openai.com) and
    # by Azure OpenAI through the azure provider. Resolve the effective OpenAI base arg>global>env>default
    # exactly as the chat handler does, so a custom base set via litellm.api_base or
    # OPENAI_BASE_URL/OPENAI_API_BASE isn't misread as the default and bridged to a /responses route it
    # lacks. A whitespace-only base collapses to the default too.
    on_foundry_openai_endpoint: Final = custom_llm_provider == "azure_ai" and azure_ai_supports_native_responses(
        model, api_base
    )
    mantle_series_name: Final = (
        _mantle_responses_series_name(model) if custom_llm_provider == "bedrock_mantle" else None
    )
    on_mantle_responses_endpoint: Final = mantle_series_name is not None
    summary_requested: Final = reasoning_summary is not None or (
        on_mantle_responses_endpoint
        and isinstance(reasoning_effort, Mapping)
        and reasoning_effort.get("summary") is not None
    )
    gpt_series_name: Final = mantle_series_name or series_model
    on_constraint_enforcing_endpoint: Final = (
        custom_llm_provider == "azure" or on_mantle_responses_endpoint or _targets_openai_api(api_base)
    )
    chat_rejects_function_tools: Final = (
        has_function_tool
        and reasoning_active
        and (
            foundry_chat_rejects_function_tools_while_reasoning(series_model, reasoning_effort)
            if on_foundry_openai_endpoint
            else (
                OpenAIGPT5Config.is_model_gpt_5_4_plus_model(gpt_series_name)
                and (
                    reasoning_effort is not None
                    or (
                        on_constraint_enforcing_endpoint
                        and OpenAIGPT5Config.is_model_gpt_5_6_plus_model(gpt_series_name)
                        and model_info.get("default_reasoning_effort") != "none"
                    )
                )
            )
        )
    )
    series_row: Final = model_info if series_model == model else catalog_entry(series_model, custom_llm_provider) or {}
    supported_endpoints: Final = series_row.get("supported_endpoints")
    chat_rejects_max_effort: Final = (
        requested_effort == "max"
        and (on_constraint_enforcing_endpoint or on_foundry_openai_endpoint)
        and series_row.get("supports_max_reasoning_effort") is True
        and isinstance(supported_endpoints, Sequence)
        and not isinstance(supported_endpoints, str)
        and "/v1/responses" in supported_endpoints
    )
    if (
        (custom_llm_provider in ("openai", "azure") or on_foundry_openai_endpoint or on_mantle_responses_endpoint)
        and model_info.get("mode") != "responses"
        and (
            OpenAIGPT5Config.is_openai_gpt_5_model(gpt_series_name)
            if custom_llm_provider == "openai"
            else OpenAIGPT5Config.is_model_gpt_5_model(gpt_series_name)
        )
        and not OpenAIGPT5Config.is_model_gpt_5_search_model(gpt_series_name)
        and (
            (reasoning_effort is not None and summary_requested)
            or chat_rejects_function_tools
            or chat_rejects_max_effort
            or (carries_tool_search and on_constraint_enforcing_endpoint)
            or (web_search_options is not None and on_mantle_responses_endpoint)
        )
    ):
        model_info["mode"] = "responses"
        model = model.replace("responses/", "")

    return model_info, model


def chat_completion_ends_in_responses_api(
    model: str | None,
    custom_llm_provider: str | None,
    deployment_model_info: Mapping[str, object] | None = None,
    *,
    tools: Sequence[Mapping[str, object]] | None = None,
    reasoning_effort: str | Mapping[str, object] | None = None,
    reasoning_summary: object | None = None,
    api_base: str | None = None,
    base_model: str | None = None,
) -> bool:
    """Whether chat completion for this model is served by a Responses API.

    Encrypted reasoning can be replayed only there. A normal chat provider cannot
    verify the block, so the messages adapter strips it. ``chatgpt``, a ``responses/``
    model, a deployment pinned to ``mode: responses``, and a request whose tools or
    reasoning effort the bridge sends to Responses keep it.
    """
    if not model:
        return False
    try:
        resolved_model, provider = resolve_model_and_provider_for_metadata(model, custom_llm_provider)
    except Exception as error:  # noqa: BLE001  # unknown model names must not fail message translation
        verbose_logger.debug("responses replay check failed for %s: %s", model, error)
        return False
    declared_base_model: Final = None if deployment_model_info is None else deployment_model_info.get("base_model")
    model_info, _resolved = responses_api_bridge_check(
        model=resolved_model,
        custom_llm_provider=provider,
        tools=tools,
        reasoning_effort=reasoning_effort,
        reasoning_summary=reasoning_summary,
        api_base=api_base,
        deployment_model_info=deployment_model_info,
        base_model=base_model or (declared_base_model if isinstance(declared_base_model, str) else None),
    )
    return model_info.get("mode") == "responses"


def _is_interactions_eligible_target(
    model: str,
    custom_llm_provider: str,
    litellm_params: Mapping[str, object] | None,
) -> bool:
    if custom_llm_provider not in _INTERACTIONS_ELIGIBLE_PROVIDERS:
        return False
    if custom_llm_provider in ("vertex_ai", "vertex_ai_beta"):
        return get_vertex_ai_model_route(model=model, litellm_params=litellm_params) == VertexAIModelRoute.GEMINI
    return True


_GENERATE_CONTENT_ONLY_KEYS: Final = frozenset(
    {
        "generationConfig",
        "generation_config",
        "cached_content",
        "cachedContent",
        "previous_interaction_id",
        "environment",
        "service_tier",
        "video_metadata",
    }
)
_VERTEX_LOCATION_KEYS: Final = ("vertex_location", "vertex_ai_location")
_VERTEX_LOCATION_ENV_VARS: Final = ("VERTEXAI_LOCATION", "VERTEX_LOCATION")


def _relies_on_ambient_vertex_location(custom_llm_provider: str, *param_sources: Mapping[str, object] | None) -> bool:
    if custom_llm_provider not in ("vertex_ai", "vertex_ai_beta"):
        return False
    if any(any((source or {}).get(key) for key in _VERTEX_LOCATION_KEYS) for source in param_sources):
        return False
    return bool(litellm.vertex_location) or any(get_secret_str(name) for name in _VERTEX_LOCATION_ENV_VARS)


def _needs_generate_content(*param_sources: Mapping[str, object] | None) -> bool:
    sources: Final = tuple(source or {} for source in param_sources)
    extra_bodies: Final = (str_keyed_mapping(source.get("extra_body")) or {} for source in sources)
    return any(
        not _GENERATE_CONTENT_ONLY_KEYS.isdisjoint(params) or _names_a_file_search_store(params.get("tools"))
        for params in (*sources, *extra_bodies)
    )


def _names_a_file_search_store(tools: object) -> bool:
    return any(
        tool.get("type") == "file_search" or "file_search" in tool
        for tool in (str_keyed_mapping(entry) or {} for entry in as_object_list(tools) or ())
    )


_GEMINI_MEDIA_SLICE_KEYS: Final = GEMINI_FILE_INSPECTION_KEYS | {"video_metadata"}


def _with_nested_mappings(fields: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return (fields, *(nested for nested in map(str_keyed_mapping, fields.values()) if nested is not None))


def _message_carries_a_media_slice(message: object) -> bool:
    parts: Final = (
        str_keyed_mapping(part) or {}
        for part in as_object_list((str_keyed_mapping(message) or {}).get("content")) or ()
    )
    return any(_part_carries_a_media_slice(part) for part in parts)


def _part_carries_a_media_slice(part: Mapping[str, object]) -> bool:
    return any(not _GEMINI_MEDIA_SLICE_KEYS.isdisjoint(fields) for fields in _with_nested_mappings(part))


def carries_a_media_slice(messages: object) -> bool:
    """Whether a content part asks Gemini to read only part of a file, a clip, or a sheet. Interactions has no
    field for these, so sending the request there reads and bills the whole file."""
    return any(_message_carries_a_media_slice(message) for message in as_object_list(messages) or ())


def _is_gemini_4_or_newer(model: str) -> bool:
    generation: Final = _GEMINI_GENERATION.match(model.rsplit("/", 1)[-1].lower())
    return generation is not None and int(generation.group(1)) >= _FIRST_GEMINI_GENERATION_ON_INTERACTIONS


def _routes_chat_to_interactions_by_default(model: str, custom_llm_provider: str) -> bool:
    """The cost map row's ``gemini_routes_chat_to_interactions`` flag decides, the provider's own row before
    the bare one, so a model whose name carries no generation number can be described by its row. A model
    with no flagged row falls back to the generation number in its name."""
    bare: Final = model.rsplit("/", 1)[-1]
    prefix: Final = "vertex_ai" if custom_llm_provider in ("vertex_ai", "vertex_ai_beta") else "gemini"
    rows: Final = (str_keyed_mapping(litellm.model_cost.get(name)) for name in (f"{prefix}/{bare}", bare))
    flags: Final = (row.get("gemini_routes_chat_to_interactions") for row in rows if row is not None)
    flag: Final = next((flag for flag in flags if isinstance(flag, bool)), None)
    return _is_gemini_4_or_newer(model) if flag is None else flag


def _explicit_use_interactions(optional_params: Mapping[str, object] | None) -> bool | None:
    if optional_params is None:
        return None
    direct: Final = optional_params.get("use_interactions")
    if isinstance(direct, bool):
        return direct
    nested: Final = str_keyed_mapping(optional_params.get("extra_body"))
    if nested is not None and isinstance(nested.get("use_interactions"), bool):
        return bool(nested["use_interactions"])
    return None


def _catalog_row(model: str, custom_llm_provider: str) -> Mapping[str, object] | None:
    try:
        return str_keyed_mapping(get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider))
    except Exception as exc:  # noqa: BLE001  # capability lookup must not fail request dispatch
        verbose_logger.debug("interactions routing model info lookup failed: %s", exc)
        return None


_INTERACTIONS_HARM_TYPES: Final = frozenset(
    {"hate_speech", "dangerous_content", "harassment", "sexually_explicit", "jailbreak"}
)
_INTERACTIONS_HARM_THRESHOLDS: Final = frozenset(
    {"block_low_and_above", "block_medium_and_above", "block_only_high", "block_none", "off"}
)
_INTERACTIONS_HARM_METHODS: Final = frozenset({"severity", "probability"})
_SAFETY_SETTING_KEYS: Final = ("safety_settings", "safetySettings")


def _interactions_safety_setting(setting: object, custom_llm_provider: str) -> Mapping[str, str] | None:
    fields: Final = str_keyed_mapping(setting) or {}
    category: Final = fields.get("category")
    raw_threshold: Final = fields.get("threshold")
    raw_method: Final = fields.get("method")
    if not isinstance(category, str) or not isinstance(raw_threshold, str):
        return None
    harm_type: Final = category.lower().removeprefix("harm_category_")
    lowered: Final = raw_threshold.lower()
    threshold: Final = "off" if lowered == "block_none" and custom_llm_provider == "gemini" else lowered
    method: Final = raw_method.lower() if isinstance(raw_method, str) else None
    known_method: Final = method is None or method in _INTERACTIONS_HARM_METHODS
    if harm_type not in _INTERACTIONS_HARM_TYPES or threshold not in _INTERACTIONS_HARM_THRESHOLDS or not known_method:
        return None
    return {"type": harm_type, "threshold": threshold, **({"method": method} if method is not None else {})}


def _global_safety_settings() -> object:
    return litellm.vertex_ai_safety_settings  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]  # module global is an untyped dict


def _named_safety_settings(params: Mapping[str, object]) -> object:
    return next((params[key] for key in _SAFETY_SETTING_KEYS if params.get(key) is not None), None)


def requested_safety_settings(*param_sources: Mapping[str, object] | None) -> object:
    if _global_safety_settings() is not None:
        return _global_safety_settings()
    sources: Final = tuple(source or {} for source in param_sources)
    extra_bodies: Final = tuple(str_keyed_mapping(source.get("extra_body")) or {} for source in sources)
    return next(filter(None, map(_named_safety_settings, (*sources, *extra_bodies))), None)


def interactions_safety_settings(requested: object, custom_llm_provider: str) -> Sequence[Mapping[str, str]] | None:
    if requested is None:
        return ()
    entries: Final = as_object_list(requested)
    if entries is None:
        return None
    translated: Final = tuple(_interactions_safety_setting(entry, custom_llm_provider) for entry in entries)
    return None if any(setting is None for setting in translated) else tuple(filter(None, translated))


def should_route_to_interactions_api(
    *,
    model: str,
    custom_llm_provider: str,
    optional_params: object = None,
    litellm_params: object = None,
    deployment_model_info: object = None,
    skip_bridge: object = False,
    asks_for_penalty: bool = False,
    tools: object = None,
    service_tier: str | None = None,
    messages: object = None,
) -> bool:
    if bool(skip_bridge):
        return False
    llm_map: Final = str_keyed_mapping(litellm_params)
    if not _is_interactions_eligible_target(model, custom_llm_provider, llm_map):
        return False

    explicit_toggle: Final = _explicit_use_interactions(str_keyed_mapping(optional_params))
    if explicit_toggle is not None:
        return explicit_toggle

    pinned_mode: Final = deployment_routing_mode(
        deployment_model_info.model_dump(exclude_none=True)
        if isinstance(deployment_model_info, BaseModel)
        else str_keyed_mapping(deployment_model_info),
        custom_llm_provider,
    )
    if pinned_mode == "interactions":
        return True

    catalog_row: Final = _catalog_row(model, custom_llm_provider)
    if catalog_row is not None and catalog_row.get("mode") == "interactions":
        return True

    if bool(litellm.route_all_chat_gemini_to_interactions):
        return True
    return (
        _routes_chat_to_interactions_by_default(model, custom_llm_provider)
        and interactions_safety_settings(
            requested_safety_settings(str_keyed_mapping(optional_params), llm_map), custom_llm_provider
        )
        is not None
        and not asks_for_penalty
        and service_tier is None
        and not _names_a_file_search_store(tools)
        and not carries_a_media_slice(messages)
        and not _needs_generate_content(str_keyed_mapping(optional_params), llm_map)
        and not _relies_on_ambient_vertex_location(custom_llm_provider, str_keyed_mapping(optional_params), llm_map)
    )


def resolve_bridge_allowed_openai_params(
    *,
    raw_allowed: object,
    bridges_to_responses_api: bool,
    bridges_to_interactions_api: bool,
    effort: DeploymentReasoningEffort,
    model: str,
    custom_llm_provider: str,
    base_model: object,
) -> tuple[str, ...] | None:
    existing: Final = None if raw_allowed is None else allowed_openai_param_names(raw_allowed)
    needs_reasoning: Final = (
        bridges_to_responses_api
        or bridges_to_interactions_api
        or reasoning_effort_needs_allowing(
            effort,
            model=model,
            custom_llm_provider=custom_llm_provider,
            base_model=base_model if isinstance(base_model, str) else None,
        )
    )
    if not needs_reasoning:
        return tuple(existing) if existing is not None else None
    extra_interactions: Final = _INTERACTIONS_ALLOWED_OPENAI_PARAMS if bridges_to_interactions_api else ()
    agent_api_tools: Final = (
        perplexity_agent_api_tool_params(model, custom_llm_provider) if bridges_to_responses_api else ()
    )
    return (*(existing or ()), "reasoning_effort", *agent_api_tools, *extra_interactions)


def strip_interactions_routing_params(raw_params: object) -> Mapping[str, object]:
    mapped: Final = str_keyed_mapping(raw_params)
    if mapped is None:
        return MappingProxyType({})
    nested_eb: Final = str_keyed_mapping(mapped.get("extra_body"))
    has_top: Final = "use_interactions" in mapped
    has_nested: Final = nested_eb is not None and "use_interactions" in nested_eb
    if not has_top and not has_nested:
        return mapped
    without_top: Final = {k: v for k, v in mapped.items() if k not in ("use_interactions", "extra_body")}
    if nested_eb is None:
        return MappingProxyType(without_top)
    cleaned_eb: Final = {k: v for k, v in nested_eb.items() if k != "use_interactions"}
    if cleaned_eb:
        return MappingProxyType({**without_top, "extra_body": cleaned_eb})
    return MappingProxyType(without_top)


def resolve_bridge_tool_choice(
    tool_choice: object,
    *,
    bridges_to_interactions_api: bool,
    model: str,
    custom_llm_provider: str,
    drop_params: bool,
) -> object:
    mapped: Final = str_keyed_mapping(tool_choice)
    is_plain_or_chat_shaped: Final = (
        mapped is None or "allowed_tools" not in mapped or is_allowed_tools_tool_choice(tool_choice)
    )
    if bridges_to_interactions_api or is_plain_or_chat_shaped:
        return tool_choice
    if drop_params:
        return None
    raise UnsupportedParamsError(
        message=(f"Invalid tool choice, tool_choice={tool_choice}. Please ensure tool_choice follows the OpenAI spec"),
        model=model,
        llm_provider=custom_llm_provider,
        status_code=400,
    )


def _merge_vertex_bridge_params(
    base_llm_map: Mapping[str, object] | None,
    raw_kwargs_map: Mapping[str, object] | None,
) -> Mapping[str, object] | None:
    if base_llm_map is None and raw_kwargs_map is None:
        return None
    merged: Final[dict[str, object]] = dict(base_llm_map or {})  # mutable-ok: request litellm_params copy
    if raw_kwargs_map is not None:
        for key in _VERTEX_BRIDGE_PARAM_KEYS:
            if merged.get(key) is None and raw_kwargs_map.get(key) is not None:
                merged[key] = raw_kwargs_map[key]
    return merged


def dispatch_interactions_bridge(
    *,
    model: str,
    messages: object,
    headers: object,
    model_response: ModelResponse,
    api_key: object,
    api_base: object,
    acompletion: bool,
    logging_obj: object,
    processed_params: object,
    stream_options: object,
    litellm_params: object,
    raw_kwargs: object = None,
    timeout: float | httpx.Timeout | None,
    client: object,
    custom_llm_provider: str,
    stream: object,
) -> object:
    from litellm.completion_extras import interactions_api_bridge

    raw_opt: Final = str_keyed_mapping(processed_params)
    cleaned_opt: Final[dict[str, object]] = (  # mutable-ok: request optional_params copy
        {k: v for k, v in raw_opt.items() if k != "use_interactions"} if raw_opt is not None else {}
    )
    if stream_options is not None and "stream_options" not in cleaned_opt:
        cleaned_opt["stream_options"] = stream_options
    raw_kwargs_map: Final = str_keyed_mapping(raw_kwargs) or {}
    continuation_token: Final = raw_kwargs_map.get("continuation_token") or (
        str_keyed_mapping(raw_kwargs_map.get("extra_body")) or {}
    ).get("continuation_token")
    if continuation_token:
        cleaned_opt["continuation_token"] = continuation_token
    llm_map: Final = _merge_vertex_bridge_params(str_keyed_mapping(litellm_params), str_keyed_mapping(raw_kwargs))
    hdr_map: Final = str_keyed_mapping(headers)
    msg_seq: Final = _OBJECT_SEQ.validate_python(messages)
    assert isinstance(logging_obj, LiteLLMLoggingObj)
    return interactions_api_bridge.completion(
        model=model,
        messages=msg_seq,
        headers=hdr_map,
        model_response=model_response,
        api_key=api_key if isinstance(api_key, str) else None,
        api_base=api_base if isinstance(api_base, str) else None,
        acompletion=acompletion,
        logging_obj=logging_obj,
        optional_params=cleaned_opt,
        litellm_params=llm_map,
        timeout=timeout,
        client=client,
        custom_llm_provider=custom_llm_provider,
        stream=stream if isinstance(stream, bool) else None,
    )


_THINKING: Final[TypeAdapter[AnthropicThinkingParam]] = TypeAdapter(AnthropicThinkingParam)


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _requested_thinking(thinking: object) -> AnthropicThinkingParam | None:
    if thinking is None:
        return None
    try:
        return _THINKING.validate_python(thinking)
    except ValidationError:
        return None


def _chat_tools(tools: object) -> tuple[Mapping[str, object], ...]:
    return tuple(tool for item in as_object_list(tools) or () if (tool := str_keyed_mapping(item)) is not None)


def chat_request_ends_in_responses_api(chat_kwargs: Mapping[str, object]) -> bool:
    model: Final = _optional_str(chat_kwargs.get("model"))
    custom_llm_provider: Final = _optional_str(chat_kwargs.get("custom_llm_provider"))
    model_info: Final = str_keyed_mapping(chat_kwargs.get("model_info"))
    api_base: Final = _optional_str(chat_kwargs.get("api_base"))
    base_model: Final = _optional_str(chat_kwargs.get("base_model"))
    if model is None:
        return False
    if chat_completion_ends_in_responses_api(model, custom_llm_provider, model_info, api_base=api_base):
        return True
    try:
        bare_model, provider = resolve_model_and_provider_for_metadata(model, custom_llm_provider)
    except litellm.BadRequestError:
        return False
    reasoning_effort: Final = chat_kwargs.get("reasoning_effort")
    resolved_effort: Final = resolve_chat_reasoning(
        _optional_str(reasoning_effort) or str_keyed_mapping(reasoning_effort),
        _requested_thinking(chat_kwargs.get("thinking")),
        str_keyed_mapping(chat_kwargs.get("output_config")),
        model=bare_model,
        custom_llm_provider=provider,
        deployment_model_info=model_info,
        model_group=model_group_from_metadata(chat_kwargs.get("metadata"), chat_kwargs.get("litellm_metadata")),
        drop_params=drops_unsupported_params(chat_kwargs.get("drop_params")),
    ).effort.value
    return chat_completion_ends_in_responses_api(
        model,
        custom_llm_provider,
        model_info,
        tools=_chat_tools(chat_kwargs.get("tools")),
        reasoning_effort=bridge_reasoning_effort(
            resolved_effort, chat_kwargs.get("extra_body"), custom_llm_provider=provider, api_base=api_base
        ),
        reasoning_summary=peek_reasoning_summary_aliases(chat_kwargs),
        api_base=api_base,
        base_model=base_model,
    )


_CHAT_INSTRUCTIONS_DROPS: Final = frozenset({"instructions", "extra_body.instructions"})


def chat_bridge_instructions(params: Mapping[str, object]) -> str | None:
    if drop_policy(params).additional_drop_params & _CHAT_INSTRUCTIONS_DROPS:
        return None
    top_level: Final = params.get("instructions")
    instructions: Final = (
        top_level if top_level is not None else (as_str_mapping(params.get("extra_body")) or {}).get("instructions")
    )
    return instructions if isinstance(instructions, str) else None


_USER_TURN_ROLES: Final = frozenset({"user", "tool", "function"})


def _with_deployment_base_model(litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    deployment_model_info: Final = as_str_mapping(litellm_params.get("model_info"))
    if litellm_params.get("base_model") or deployment_model_info is None:
        return litellm_params
    return {**litellm_params, "base_model": deployment_model_info.get("base_model")}


def _uses_gemini_converter(model: str, provider: LlmProviders, litellm_params: Mapping[str, object]) -> bool:
    if provider == LlmProviders.VERTEX_AI:
        return (
            get_vertex_ai_model_route(model, _with_deployment_base_model(litellm_params)) == VertexAIModelRoute.GEMINI
        )
    return isinstance(
        ProviderConfigManager.get_provider_chat_config(model=model, provider=provider), VertexGeminiConfig
    )


def target_uses_gemini_converter(
    model: str, custom_llm_provider: str | None, litellm_params: Mapping[str, object]
) -> bool:
    try:
        bare_model, provider = resolve_model_and_provider_for_metadata(model, custom_llm_provider)
        return _uses_gemini_converter(bare_model, LlmProviders(provider), litellm_params)
    except (litellm.BadRequestError, ValueError):
        return False


def target_reads_gemini_slices(
    model: str, custom_llm_provider: str | None, litellm_params: Mapping[str, object]
) -> bool:
    try:
        bare_model, provider = resolve_model_and_provider_for_metadata(model, custom_llm_provider)
        return provider == LlmProviders.LITELLM_PROXY.value or _uses_gemini_converter(
            bare_model, LlmProviders(provider), litellm_params
        )
    except (litellm.BadRequestError, ValueError):
        return False


def target_rejects_model_turn_end(
    model: str, custom_llm_provider: str | None, litellm_params: Mapping[str, object]
) -> bool:
    return target_uses_gemini_converter(model, custom_llm_provider, litellm_params)


def needs_empty_user_turn_back(
    caller_last_message: Mapping[str, object] | None,
    sent_messages: Sequence[object],
    model: str,
    custom_llm_provider: str | None,
    litellm_params: Mapping[str, object],
) -> bool:
    if not is_whitespace_user_message(caller_last_message):
        return False
    if sent_messages and message_field(sent_messages[-1], "role") in _USER_TURN_ROLES:
        return False
    return target_rejects_model_turn_end(model, custom_llm_provider, litellm_params)


def empty_user_turn_for_model_turn_end(
    caller_last_message: Mapping[str, object] | None,
    sent_messages: Sequence[object],
    model: str,
    custom_llm_provider: str | None,
    litellm_params: Mapping[str, object],
) -> tuple[ChatCompletionUserMessage, ...]:
    if not needs_empty_user_turn_back(caller_last_message, sent_messages, model, custom_llm_provider, litellm_params):
        return ()
    return (ChatCompletionUserMessage(role="user", content=""),)
