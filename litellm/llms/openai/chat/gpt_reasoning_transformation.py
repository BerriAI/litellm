"""Support for OpenAI gpt-5 model family."""

import re
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import ClassVar, Final, NamedTuple, TypeAlias

import litellm
from litellm._logging import WarningLogger, verbose_logger
from litellm.litellm_core_utils.model_cost_table import VersionCached
from litellm.utils import (
    declared_flag_factory,
    declared_value_factory,
    has_catalog_entry,
    is_explicitly_disabled_factory,
    supports_factory,
)

from .gpt_transformation import OpenAIGPTConfig

_GPT_SERIES_VERSION: Final = re.compile(r"^gpt-(\d+)(?:\.(\d+))?(?=[.-]|$)")


def refused_reasoning_effort_warning(*, suggest_declared_levels: bool, suggest_base_model: bool) -> str:
    return "".join(
        (
            "Dropping %s=%r for model=%r (drop_params=True) because the model map does not mark that level "
            "supported for %r.",
            (
                " If the deployment supports it, list every level it supports in model_info.reasoning_effort_levels."
                if suggest_declared_levels
                else ""
            ),
            (
                " If the deployment name is not its underlying model, set model_info.base_model to that model."
                if suggest_base_model
                else ""
            ),
        )
    )


def _effort_level(sent_effort: object) -> str | None:
    match sent_effort:
        case str(level) | {"effort": str(level)}:
            return level
        case _:
            return None


def _sent_effort_level(sent_params: Mapping[str, object]) -> str | None:
    match sent_params:
        case {"extra_body": {"reasoning_effort": sent_effort}}:
            return _effort_level(sent_effort)
        case {"reasoning_effort": sent_effort}:
            return _effort_level(sent_effort)
        case _:
            return None


@dataclass(slots=True)
class DeferredReasoningDropWarnings:
    logger: WarningLogger
    held: tuple[tuple[str, tuple[object, ...]], ...] = ()

    def warning(self, msg: str, /, *args: object) -> None:
        self.held = (*self.held, (msg, args))

    def log_unless_dropped_effort_sent(self, sent_params: Mapping[str, object]) -> None:
        sent_effort: Final = _sent_effort_level(sent_params)
        held: Final = self.held
        self.held = ()
        for msg, args in held:
            match args:
                case ("reasoning_effort", dropped_effort, *_) if dropped_effort == sent_effort:
                    continue
                case _:
                    self.logger.warning(msg, *args)


def _catalogue_declares_default_effort() -> bool:
    """Whether the loaded cost map carries default_reasoning_effort for ANY entry.

    The map is fetched from the published branch at import time, so it can be OLDER than the
    code reading it. On such a map every model looks undeclared, and treating that as "reasoning
    is active" would silently strip temperature from the gpt-5.1/5.2/5.4 deployments that accept
    it - a regression caused purely by data lag rather than by anything about the model.

    So the absence of the key is only meaningful once the catalogue is known to carry it at all.
    A map that has never heard of the key predates the feature, and the honest answer there is
    the one litellm gave before it existed. Scanning costs ~80us on the largest published map and
    only on the fallback path, which is noise beside the request it precedes.
    """
    return any(
        isinstance(entry, dict) and "default_reasoning_effort" in entry for entry in (*litellm.model_cost.values(),)
    )


def _normalize_reasoning_effort_for_chat_completion(
    value: object,
) -> str | None:
    """Convert reasoning_effort to the string format expected by OpenAI chat completion API.

    The chat completion API expects an effort string such as 'low' or 'high'.
    Config/deployments may pass the Responses API format: {'effort': 'high', 'summary': 'detailed'}.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and "effort" in value:
        return value["effort"]
    return None


def get_effort_level(value: object) -> str | None:
    """Extract the effective effort level from reasoning_effort (string or dict).

    Use this for guards that compare effort level (e.g. xhigh validation, "none" checks).
    Ensures dict inputs like {"effort": "none", "summary": "detailed"} are correctly
    treated as effort="none" for validation purposes.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and "effort" in value:
        return value["effort"]
    return None


_get_effort_level = get_effort_level

GPT_REASONING_SERIES_MARKERS: Final = ("gpt-5", "gpt-6")
GPT_REASONING_REQUEST_SHAPE_FLAG: Final = "supports_gpt_reasoning_request_shape"
OPENAI_CHAT_LATEST_ALIAS: Final = "chat-latest"
GPT_CHAT_LATEST_DEPLOYMENT_MARKER: Final = "gpt-chat-latest"


def unsupported_reasoning_effort_message(param: str, level: str, model: str) -> str:
    return f"{param}={level} is not supported for {model}. To drop unsupported params set `litellm.drop_params = True`"


def is_chat_latest_name(model: str) -> bool:
    normalized: Final = model.split("/")[-1]
    return normalized == OPENAI_CHAT_LATEST_ALIAS or GPT_CHAT_LATEST_DEPLOYMENT_MARKER in normalized


def is_openai_chat_latest_model(model: str) -> bool:
    return is_chat_latest_name(model) and OpenAIGPTConfig.is_openai_catalog_model(model.removeprefix("openai/"))


def has_gpt_reasoning_series_marker(model: str) -> bool:
    return any(marker in model for marker in GPT_REASONING_SERIES_MARKERS)


def is_gpt_reasoning_series_name(model: str) -> bool:
    normalized: Final = model.split("/")[-1]
    return has_gpt_reasoning_series_marker(model) and "gpt-5-chat" not in normalized


class ModelMapKey(NamedTuple):
    model: str
    custom_llm_provider: str


DeclaredGPTReasoningRequestShape: TypeAlias = Callable[[ModelMapKey], bool | None]


@VersionCached
def declared_gpt_reasoning_request_shape(key: ModelMapKey) -> bool | None:
    return declared_flag_factory(
        model=key.model, custom_llm_provider=key.custom_llm_provider, key=GPT_REASONING_REQUEST_SHAPE_FLAG
    )


def takes_gpt_reasoning_request_shape(
    keys: Iterable[ModelMapKey],
    *,
    name_matches: bool,
    declared: DeclaredGPTReasoningRequestShape = declared_gpt_reasoning_request_shape,
) -> bool:
    """Whether a model takes the OpenAI reasoning-model request shape.

    The model map answers first: the first of ``keys`` whose entry sets
    ``supports_gpt_reasoning_request_shape`` decides, whether it says yes or no. ``name_matches``, the
    caller's name test, only decides for a model the map says nothing about.
    """
    listed: Final = next((answer for answer in map(declared, keys) if answer is not None), None)
    return name_matches if listed is None else listed


def is_gpt_reasoning_series_model(
    model: str,
    custom_llm_provider: str = "openai",
    declared: DeclaredGPTReasoningRequestShape = declared_gpt_reasoning_request_shape,
) -> bool:
    return takes_gpt_reasoning_request_shape(
        (ModelMapKey(model, custom_llm_provider),),
        name_matches=is_gpt_reasoning_series_name(model),
        declared=declared,
    )


class OpenAIGPT5Config(OpenAIGPTConfig):
    """Configuration for gpt-5 models including GPT-5-Codex variants.

    Handles OpenAI API quirks for the gpt-5 series like:

    - Mapping ``max_tokens`` -> ``max_completion_tokens``.
    - Dropping unsupported ``temperature`` values when requested.
    - Support for GPT-5-Codex models optimized for code generation.
    """

    OPT_IN_REASONING_EFFORTS: ClassVar[frozenset[str]] = frozenset(("xhigh",))
    ROUTE_SPECIFIC_REASONING_EFFORTS: ClassVar[frozenset[str]] = frozenset(("max",))
    LOOKS_UP_BASE_MODEL: ClassVar[bool] = False
    MODEL_MAP_PROVIDER: ClassVar[str] = "openai"

    @classmethod
    def _model_map_key(cls, model: str) -> ModelMapKey:
        return ModelMapKey(cls._model_map_lookup_name(model), cls.MODEL_MAP_PROVIDER)

    @classmethod
    def _is_gpt_5_model_name(cls, model: str) -> bool:
        return is_gpt_reasoning_series_name(model) or is_chat_latest_name(model)

    @classmethod
    def is_model_gpt_5_model(
        cls, model: str, declared: DeclaredGPTReasoningRequestShape = declared_gpt_reasoning_request_shape
    ) -> bool:
        return takes_gpt_reasoning_request_shape(
            (cls._model_map_key(model),), name_matches=cls._is_gpt_5_model_name(model), declared=declared
        )

    @classmethod
    def is_openai_gpt_5_model(
        cls, model: str, declared: DeclaredGPTReasoningRequestShape = declared_gpt_reasoning_request_shape
    ) -> bool:
        """The family check for the openai provider, where a chat-latest name OpenAI does not serve is a
        proxy alias or another gateway's model, so it keeps the unknown-model handling."""
        return takes_gpt_reasoning_request_shape(
            (cls._model_map_key(model),),
            name_matches=(
                is_openai_chat_latest_model(model) if is_chat_latest_name(model) else cls._is_gpt_5_model_name(model)
            ),
            declared=declared,
        )

    @classmethod
    def is_model_gpt_5_search_model(cls, model: str) -> bool:
        """Check if the model is a GPT-5 search variant (e.g. gpt-5-search-api).

        Search-only models have a severely restricted parameter set compared to
        regular GPT-5 models.  They are identified by name convention (contain
        both ``gpt-5`` and ``search``).  Note: ``supports_web_search`` in model
        info is a *different* concept — it indicates a model can *use* web
        search as a tool, which many non-search-only models also support.
        """
        return "gpt-5" in model and "search" in model

    @classmethod
    def is_model_gpt_5_codex_model(cls, model: str) -> bool:
        """Check if the model is specifically a GPT-5 Codex variant."""
        return "gpt-5-codex" in model

    @classmethod
    def is_model_gpt_5_2_model(cls, model: str) -> bool:
        """Check if the model is a gpt-5.2 variant (including pro)."""
        model_name: Final = model.split("/")[-1]
        return model_name.startswith("gpt-5.2") or model_name.startswith("gpt-5.4")

    @classmethod
    def is_model_gpt_5_4_model(cls, model: str) -> bool:
        """Check if the model is a gpt-5.4 variant (including pro)."""
        model_name: Final = model.split("/")[-1]
        return model_name.startswith("gpt-5.4")

    @staticmethod
    def _gpt_series_version(model: str) -> tuple[int, int] | None:
        match: Final = _GPT_SERIES_VERSION.match(model.split("/")[-1])
        if match is None:
            return None
        return int(match.group(1)), int(match.group(2) or 0)

    @classmethod
    def is_model_gpt_5_4_plus_model(cls, model: str) -> bool:
        """Check if the model is gpt-5.4 or newer (5.4, 5.5, 5.6, etc., including pro)."""
        version: Final = cls._gpt_series_version(model)
        return version is not None and version >= (5, 4)

    @classmethod
    def is_model_gpt_5_6_plus_model(cls, model: str) -> bool:
        version: Final = cls._gpt_series_version(model)
        return version is not None and version >= (5, 6)

    @classmethod
    def is_model_gpt_6_plus_model(cls, model: str) -> bool:
        version: Final = cls._gpt_series_version(model)
        return version is not None and version >= (6, 0)

    @classmethod
    def _model_map_lookup_name(cls, model: str) -> str:
        """The name this model is looked up by in the cost map.

        Identity here, because an OpenAI model name is already its map key. Azure overrides
        it: its routing prefixes are not map keys, so every capability lookup has to
        normalise the name the same way, and doing that in ONE place is what keeps the
        supports/disabled/default answers from disagreeing about which entry they read.
        """
        return model

    @classmethod
    def _supports_reasoning_effort_level(cls, model: str, level: str) -> bool:
        """Check if the model supports a specific reasoning_effort level.

        Looks up ``supports_{level}_reasoning_effort`` in the model map via
        the shared ``_supports_factory`` helper.
        Returns False for unknown models (safe fallback).
        """
        return supports_factory(
            model=cls._model_map_lookup_name(model),
            custom_llm_provider=None,
            key=f"supports_{level}_reasoning_effort",
        )

    @classmethod
    def supports_reasoning_effort_level(
        cls,
        model: str,
        level: str,
    ) -> bool:
        return cls._supports_reasoning_effort_level(model, level)

    @classmethod
    def effort_resolves_to_none(cls, model: str, effective_effort: str | None) -> bool:
        """Whether this request's reasoning effort ends up as "none", which is the single
        condition under which the provider accepts a non-default temperature or the
        top_p/logprobs sampling params.

        An explicit reasoning_effort answers outright. When the request omits it the answer
        is the model's DEFAULT effort, which only the map can state: supporting "none" is a
        different fact from defaulting to it, and reading the former as the latter is what
        forwarded temperature=0 to every gpt-5.5/5.6 deployment.

        An undeclared default resolves to False. The map not saying is not the model
        saying no, so the gate takes the conservative branch: a param the provider would
        have rejected gets dropped or refused with an actionable error, and a model
        released before its map entry declares a default needs no code change to be safe.
        """
        if effective_effort is not None:
            return effective_effort == "none"
        declared: Final = declared_value_factory(
            model=cls._model_map_lookup_name(model),
            custom_llm_provider=None,
            key="default_reasoning_effort",
        )
        if declared is not None:
            return declared == "none"
        if not _catalogue_declares_default_effort():
            return cls._supports_reasoning_effort_level(model, "none")
        return False

    @classmethod
    def is_reasoning_effort_level_explicitly_disabled(cls, model: str, level: str) -> bool:
        """Return True only when the model map explicitly sets the capability to False.

        A missing key is not a disable. Unknown models pass through.
        """
        return is_explicitly_disabled_factory(
            model=cls._model_map_lookup_name(model),
            custom_llm_provider=None,
            key=f"supports_{level}_reasoning_effort",
        )

    @classmethod
    def _is_reasoning_effort_level_explicitly_disabled(cls, model: str, level: str) -> bool:
        return cls.is_reasoning_effort_level_explicitly_disabled(model, level)

    @classmethod
    def row_declared_reasoning_efforts(cls, model: str) -> tuple[str, ...] | None:
        from litellm.litellm_core_utils.reasoning_effort_capability import declared_reasoning_efforts_for_map_key

        own_levels: Final = declared_reasoning_efforts_for_map_key(cls._model_map_lookup_name(model))
        if own_levels is None and is_chat_latest_name(model):
            return declared_reasoning_efforts_for_map_key(OPENAI_CHAT_LATEST_ALIAS)
        return own_levels

    @classmethod
    def refuses_reasoning_effort_level(cls, model: str, level: str) -> bool:
        """The chat gate for any requested effort level, read off the model's map row alone.

        A row that lists its levels in reasoning_effort_levels answers whole, max included, since
        that list is how the map describes a model whose set the per-level flags cannot express
        (chat-latest takes medium alone, and no flag can turn high off). A chat-latest deployment name
        with no row of its own reads the chat-latest row, since its name is what put it in this family.

        Otherwise an opt-in level (xhigh here; Azure adds none) is refused unless the row says true,
        since the providers rejected it on most of the family when it arrived. Every other level is
        refused only when the row says false: a model the map never heard of, or a row without the
        flag, keeps forwarding what it was sent, and a level with no flag at all (medium, high) is
        never refused. So a new model in the family needs its map row and no code change, the
        row being the whole contract.

        A route-specific level (max) is never refused by the flags on either gate: the same model
        honors it on Responses and refuses it on Chat Completions, so one row flag cannot gate it
        on either route. Chat forwards it for the Responses bridge and a plain chat call gets the
        provider's own 400, exactly as before the gate read every level.
        """
        declared: Final = cls.row_declared_reasoning_efforts(model)
        if declared is not None:
            return level not in declared
        if level in cls.ROUTE_SPECIFIC_REASONING_EFFORTS:
            return False
        if level in cls.OPT_IN_REASONING_EFFORTS:
            return not cls._supports_reasoning_effort_level(model, level)
        return cls.is_reasoning_effort_level_explicitly_disabled(model, level)

    @classmethod
    def row_disables_reasoning_effort_level(cls, model: str, level: str) -> bool:
        """The Responses gate: the row's declared levels when it lists them, else opt-out for
        every level except the route-specific ones."""
        declared: Final = cls.row_declared_reasoning_efforts(model)
        if declared is not None:
            return level not in declared
        if level in cls.ROUTE_SPECIFIC_REASONING_EFFORTS:
            return False
        return cls.is_reasoning_effort_level_explicitly_disabled(model, level)

    def get_supported_openai_params(self, model: str) -> list[str]:
        if self.is_model_gpt_5_search_model(model):
            return [
                "max_tokens",
                "max_completion_tokens",
                "stream",
                "stream_options",
                "web_search_options",
                "service_tier",
                "safety_identifier",
                "response_format",
                "user",
                "store",
                "verbosity",
                "max_retries",
                "extra_headers",
            ]

        from litellm.utils import supports_tool_choice

        base_gpt_series_params: Final = super().get_supported_openai_params(model=model)
        gpt_5_only_params: Final = ["reasoning_effort", "verbosity"]
        base_gpt_series_params.extend(gpt_5_only_params)
        if not is_chat_latest_name(model) and not supports_tool_choice(model=model):
            base_gpt_series_params.remove("tool_choice")

        non_supported_params: Final = [
            "presence_penalty",
            "frequency_penalty",
            "stop",
            "logit_bias",
            "modalities",
            "prediction",
            "audio",
            "web_search_options",
        ]

        # gpt-5.1/5.2 support logprobs, top_p, top_logprobs when reasoning_effort="none"
        if not self._supports_reasoning_effort_level(model, "none"):
            non_supported_params.extend(["logprobs", "top_p", "top_logprobs"])

        return [param for param in base_gpt_series_params if param not in non_supported_params]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
        *,
        declared_reasoning_efforts: Collection[str] | None = None,
        reasoning_drop_logger: WarningLogger = verbose_logger,
    ) -> dict[str, object]:
        if self.is_model_gpt_5_search_model(model):
            if "max_tokens" in non_default_params:
                optional_params["max_completion_tokens"] = non_default_params.pop("max_tokens")
            return super()._map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=drop_params,
            )

        # Dict inputs like {"effort": "none", "summary": "detailed"} are judged by their effort
        # string so the gate, the sampling guard, and the temperature guard all see one level.
        raw_reasoning_effort: Final = non_default_params.get("reasoning_effort") or optional_params.get(
            "reasoning_effort"
        )
        requested_effort: Final = get_effort_level(raw_reasoning_effort)

        # Normalize dict reasoning_effort to string for Chat Completions API.
        # Example: {"effort": "high", "summary": "detailed"} -> "high"
        if isinstance(raw_reasoning_effort, dict) and "effort" in raw_reasoning_effort:
            normalized: Final = _normalize_reasoning_effort_for_chat_completion(raw_reasoning_effort)
            if normalized is not None:
                if "reasoning_effort" in non_default_params:
                    non_default_params["reasoning_effort"] = normalized
                if "reasoning_effort" in optional_params:
                    optional_params["reasoning_effort"] = normalized

        if (
            requested_effort is not None
            and requested_effort not in (declared_reasoning_efforts or ())
            and self.refuses_reasoning_effort_level(model, requested_effort)
        ):
            if litellm.drop_params or drop_params:
                reasoning_drop_logger.warning(
                    refused_reasoning_effort_warning(
                        suggest_declared_levels=declared_reasoning_efforts is not None,
                        suggest_base_model=self.LOOKS_UP_BASE_MODEL
                        and not has_catalog_entry(self._model_map_lookup_name(model), None),
                    ),
                    "reasoning_effort",
                    requested_effort,
                    model,
                    self._model_map_lookup_name(model),
                )
                non_default_params.pop("reasoning_effort", None)
                optional_params.pop("reasoning_effort", None)
            else:
                raise litellm.utils.UnsupportedParamsError(
                    message=unsupported_reasoning_effort_message("reasoning_effort", requested_effort, model),
                    status_code=400,
                )

        # The level the provider will see: None once dropped, so the guards below judge by the model's default effort
        effective_effort: Final = get_effort_level(
            non_default_params.get("reasoning_effort") or optional_params.get("reasoning_effort")
        )

        ################################################################
        # max_tokens is not supported for gpt-5 models on OpenAI API
        # Relevant issue: https://github.com/BerriAI/litellm/issues/13381
        ################################################################
        if "max_tokens" in non_default_params:
            optional_params["max_completion_tokens"] = non_default_params.pop("max_tokens")

        # gpt-5.1/5.2 support logprobs, top_p, top_logprobs only when reasoning_effort="none"
        supports_none: Final = self._supports_reasoning_effort_level(model, "none")
        if supports_none:
            sampling_params: Final = ["logprobs", "top_logprobs", "top_p"]
            has_sampling: Final = any(p in non_default_params for p in sampling_params)
            if has_sampling and not self.effort_resolves_to_none(model, effective_effort):
                if litellm.drop_params or drop_params:
                    for p in sampling_params:
                        non_default_params.pop(p, None)
                else:
                    raise litellm.utils.UnsupportedParamsError(
                        message=(
                            f"{model} only supports logprobs, top_p, top_logprobs when reasoning_effort "
                            "resolves to 'none', either set explicitly on the request or declared as the "
                            f"model's default_reasoning_effort. Current reasoning_effort={effective_effort!r}. "
                            "To drop unsupported params set `litellm.drop_params = True`"
                        ),
                        status_code=400,
                    )

        if "temperature" in non_default_params:
            temperature_value: Final = non_default_params.pop("temperature")
            if temperature_value is not None:
                # a non-default temperature rides on the effort resolving to "none", not on
                # the model merely supporting it
                if (supports_none and self.effort_resolves_to_none(model, effective_effort)) or temperature_value == 1:
                    optional_params["temperature"] = temperature_value
                elif litellm.drop_params or drop_params:
                    pass
                else:
                    raise litellm.utils.UnsupportedParamsError(
                        message=(
                            f"{model} doesn't support temperature={temperature_value} while reasoning is "
                            "active. Only temperature=1 is supported unless reasoning_effort resolves to "
                            "'none', either set explicitly on the request or declared as the model's "
                            "default_reasoning_effort. "
                            "To drop unsupported params set `litellm.drop_params = True`"
                        ),
                        status_code=400,
                    )
        return super()._map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
        )
