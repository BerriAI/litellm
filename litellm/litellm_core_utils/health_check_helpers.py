"""
Helper functions for health check calls.
"""

import base64
import itertools
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeVar

from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, str_param
from litellm.litellm_core_utils.model_cost_table import published
from litellm.llms.base_llm.ocr.transformation import DocumentType
from litellm.rust_bridge import runtime
from litellm.rust_bridge.ocr.entrypoints import NATIVE_OCR_HEALTH_CHECK_DOCUMENT
from litellm.types.utils import LIST_BATCHES_SUPPORTED_PROVIDERS

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.utils import ImageResponse

_ImageAnswer = TypeVar("_ImageAnswer")


# Minimal image for health checks - base64 encoded 512x512 blue circle on a white background PNG
TEST_IMAGE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAgAAAAIACAIAAAB7GkOtAAAJk0lEQVR42u3VQREAIRADwVWCOmTjBVzwSLorCri6nbkAVBpPACAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACACAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACACAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACAIAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACAIAAAAgAAAIAZdY+HgEBgIRr/meeGgGA8EMvDAgAuPh6gACAi68HCAA4+mKAAICjLwYIALj7SoAAgLuvBAgA7r4pAQKAu29KgADg7psSIAA4/SYDCADuvikBAoDTbzKAAOD0mwwgADj9JgMIAE6/yQACgNNvMoAA4PSbDCAAOP0mAwgATr/JAAKA668BIAA4/TKAAOD0mwwgALj+pgEIAE6/yQACgOtvGoAA4PSbDCAAuP6mAQgATr/JAAKA628agADg9JsMIAC4/qYBCACuv2kAAoDrbxqAAOD0mwwgALj+pgEIAK6/aQACgOtvGoAA4PqbBiAArr+ZBiAATr+ZDCAArr+ZBiAArr+ZBiAArr+ZBiAArr+ZBggArr+ZBggArr+ZBggArr+ZBggArr+ZBggArr+ZBggArr+ZBggAAmAmAAKA62+mAQKA62+mAQKA62/m1xYAXH/TAAQA1980AAHA9TcNQAAEwEwAEADX30wDEADX30wDEADX30wDEADX30wDEAABMBMABMD1N9MABMD1N9MABEAAzAQAAXD9zTQAAXD9zTRAABAAMwEQAFx/Mw0QAFx/Mw0QAATATAAEANffTAMEANffTAMEAAEwEwABwPU30wABQADMBEAAXH8z0wABcP3NTAMEQADMTAAEwPU3Mw0QAAEwMwEQANffTAMQAAEwEwAEwPU30wAEQADMBAABcP3NNAABEAAzAUAAXH8zDUAABMBMABAA199MAwQAATATAAHA9TfTAAFAAMwEQABw/c00QAAQADMBEAAEwEwABMD1NzMNEAABMDMBEADX38w0QAAEwMwEQAAEwMwEQABcfzPTAAEQADMTAAEQADMTAAFw/c1MAwRAAMxMAARAAMxMAATA9TczDRAAATATAARAAMwEAAFw/c00AAEQADMBQAAEwEwAEADX30wDBAABMBMAAUAAzARAABAAMwEQAFx/Mw0QAAEwMwEQAAEwMwEQAAEwMwEQANffzDRAAATAzARAAATAzARAAATAzARAAATAzARAAFx/M9MAARAAMxMAARAAMxMAARAAMxMAARAAMxMAAXD9zUwDBEAAzEwABEAAzAQAARAAMwFAAATATAAQAAEwEwABQADMBEAAEAAzARAAXH8zDRAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAAATAzARAA19/MNEAANMDM9UcABMBMABAAATATAAHwBAJgJgACgACYCYAAIABmAiAA+IvMBEAABMDMBEAABMDMBEAABMDMBEAABMDMBEAABMDMBEAABMDMBEAABMDMBEAABMDMBEAABMDMBEAABMDMBEAANMDMXH8BEAAzEwABEAAzEwABEAAzEwABEAAzEwABEAAzEwABEAAzAUAABMBMABAADTBz/REAATATAAFAAMwEQAAQADMBEAAEwEwABAANMHP9BUAAzEwABEAAzEwABEAAzEwABEAAzEwABEADzMz1FwABMDMBEAABMDMBEAABMDMBEAANMDPXXwAEwMwEQAAEwMwEQAAEwMwEQAA0wMxcfwEQADMTAAEQADMBQAA0wMz1RwAEwEwAEAABMBMABEADzFx/AUAAzARAABAAMwEQADTAzPUXAATATAAEAAEwEwABQAPMXH8BEAAzEwABEAAzEwAB0AAzc/0FQADMTAAEQAPMzPUXAAEwMwEQAAEwMwEQAA0wM9dfAATAzARAADTAzFx/ARAAMwFAADTAzPVHAATATAAQAA0wc/0RAAEwEwAEQAPMXH8EQADMBAAB0AAz118AEAAzARAANMDM9RcABMBMAAQADTBz/QUAATATAAFAA8xcfwFAA8xcfwFAAMwEQADQADPXXwAEwMwEQAA0wMxcfwHQADNz/QVAAMxMAARAA8xcfwRAA8xcfwRAAMwEAAHQADPXHwHQADPXHwEQADMBQAA0wMz1RwA0wMz1RwAEwEwAEAANMHP9BQANMHP9BQANMHP9BQANMHP9BQABMBMAAUADzFx/AUADzFx/AUADzFx/AUADzFx/AUADzFx/AUADzPVHABAAEwAEAA0w1x8BQAPM9UcA0ABz/REANMBcfwQADTDXHwHQADPXHwHQADPXHwHQADPXHwHQADPXHwHQADPXHwGQATOnHwHQADPXHwHQADPXXwDQADPXXwDQADPXXwDQADPXXwCQAXP6EQA0wFx/BAANMNcfAUADzPVHAJABc/oRADTAXH8EABkwpx8BQAPM9UcAkAFz+hEANMBcfwQAGTCnHwFAA8z1RwCQAXP6EQBkwJx+BAANMNcfAUAGzOlHAJABc/oRAGTA6QcBQAacfhAAZMDpRwBABpx+BABkwOlHAEAGnH4EAJTA3UcAQAacfgQAlMDdRwBACdx9BACUwN1HAEAJ3H0EAJTA3UcAQAwcfQQAmmLgsyIA0NIDHw4BgJYe+DQIAISHwVMjAJDQDI+AAAAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACACAAAAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACAAAAgAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACAAAAgAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACAAAAgCAAAAgAAAIAAACAIAAACAAAAgAAAIAgAAAIAAACAAAAgCAAAAIAABNHpialFcmLajuAAAAAElFTkSuQmCC"


IMAGE_EDIT_HEALTH_CHECK_PROMPT: Final = (
    "Add a small yellow star in the top right corner of this simple drawing of a blue circle on a white background"
)

ANTHROPIC_MESSAGES_HEALTH_CHECK_MAX_TOKENS: Final = 16
RESPONSES_HEALTH_CHECK_MIN_OUTPUT_TOKENS: Final = 16
INTERACTIONS_ENDPOINT: Final = "/v1beta/interactions"
INTERACTIONS_HEALTH_CHECK_PROMPT: Final = "Reply with only the word OK."
WILDCARD_HEALTH_CHECK_SERVED_MODEL_COUNT: Final = 2
WILDCARD_HEALTH_CHECK_PROVIDER_MODEL_COUNT: Final = 3
BEDROCK_ANY_MODEL_ROUTES: Final = frozenset({"converse", "invoke"})
EXTRACTION_HEALTH_CHECK_FIELDS: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {"reachable": MappingProxyType({"type": "text", "instructions": "Any word from the text"})}
)


def responses_health_check_params(model_params: Mapping[str, object]) -> Mapping[str, object]:
    params: Final = {k: v for k, v in model_params.items() if k not in ("messages", "max_tokens")}
    max_tokens: Final = model_params.get("max_tokens")
    if not isinstance(max_tokens, int) or "max_output_tokens" in params:
        return params
    return {**params, "max_output_tokens": max(max_tokens, RESPONSES_HEALTH_CHECK_MIN_OUTPUT_TOKENS)}


def _cost_map_list(model: str, custom_llm_provider: str, field: str) -> Sequence[object]:
    model_cost: Final = published()
    row: Final = as_str_mapping(model_cost.get(f"{custom_llm_provider}/{model}")) or as_str_mapping(
        model_cost.get(model)
    )
    return (as_object_list(row.get(field)) if row is not None else None) or ()


def interactions_health_check_params(model_params: Mapping[str, object]) -> Mapping[str, object]:
    params: Final = {"input": INTERACTIONS_HEALTH_CHECK_PROMPT, **model_params}
    sent: Final = {k: v for k, v in params.items() if k not in ("messages", "stream", "background", "store")}
    return {**sent, "store": False}


def interactions_health_check_mode(model: str, custom_llm_provider: str) -> Literal["interactions"] | None:
    from litellm.interactions.utils import get_provider_interactions_api_config

    if get_provider_interactions_api_config(provider=custom_llm_provider) is None:
        return None
    endpoints: Final = _cost_map_list(model, custom_llm_provider, "supported_endpoints")
    if tuple(endpoints) == (INTERACTIONS_ENDPOINT,):
        return "interactions"
    return None


def native_health_check_mode(
    model: str, custom_llm_provider: str | None
) -> Literal["anthropic_messages", "realtime", "interactions"] | None:
    if custom_llm_provider is None:
        return None
    return provider_family_health_check_mode(model, custom_llm_provider) or interactions_health_check_mode(
        model, custom_llm_provider
    )


def provider_family_health_check_mode(
    model: str, custom_llm_provider: str
) -> Literal["anthropic_messages", "realtime"] | None:
    if custom_llm_provider == "soniox":
        from litellm.llms.soniox.common_utils import soniox_health_check_mode

        return soniox_health_check_mode(model)
    if custom_llm_provider == "elevenlabs":
        from litellm.llms.elevenlabs.common_utils import elevenlabs_health_check_mode

        return elevenlabs_health_check_mode(model)
    if custom_llm_provider == "vertex_ai":
        from litellm.llms.vertex_ai.realtime.transformation import VertexAIRealtimeConfig

        return VertexAIRealtimeConfig.health_check_mode(model)
    if custom_llm_provider != "bedrock_mantle":
        return None
    from litellm.llms.bedrock_mantle.common_utils import mantle_health_check_mode

    return mantle_health_check_mode(model)


def cost_map_entry(model: str) -> Mapping[str, object]:
    return as_str_mapping(published().get(model)) or MappingProxyType({})


def bills_per_generated_clip(entry: Mapping[str, object]) -> bool:
    return bool(entry.get("output_cost_per_image")) and not entry.get("output_cost_per_token")


def _priced_per_generated_clip(model: str, custom_llm_provider: str) -> bool:
    return any(bills_per_generated_clip(cost_map_entry(name)) for name in (model, f"{custom_llm_provider}/{model}"))


def _cost_map_mode(model: str) -> str | None:
    from litellm.litellm_core_utils.health_check_utils import OPTIONAL_STR

    return OPTIONAL_STR.validate_python(cost_map_entry(model).get("mode"))


def default_health_check_mode(requested_model: str, model: str, custom_llm_provider: str) -> str:
    return (
        native_health_check_mode(model=model, custom_llm_provider=custom_llm_provider)
        or _cost_map_mode(requested_model)
        or _cost_map_mode(model)
        or "chat"
    )


def get_image_file_for_health_check() -> bytes:
    """Return the image used for health checks."""
    return base64.b64decode(TEST_IMAGE_BASE64)


def _decisions_health_check_questions(model: str, custom_llm_provider: str) -> Mapping[str, Mapping[str, object]]:
    import litellm
    from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
    from litellm.utils import ProviderConfigManager

    provider: Final = next((member for member in litellm.LlmProviders if member.value == custom_llm_provider), None)
    config: Final = (
        ProviderConfigManager.get_custom_provider_decisions_config(model, custom_llm_provider)
        if provider is None
        else ProviderConfigManager.get_provider_decisions_config(model=model, provider=provider)
    )
    questions: Final = BaseDecisionsConfig.health_check_questions if config is None else config.health_check_questions
    return {name: dict(question) for name, question in questions.items()}


def _ocr_health_check_document(model: str, custom_llm_provider: str) -> DocumentType:
    native: Final = NATIVE_OCR_HEALTH_CHECK_DOCUMENT.load()
    if native is None:
        raise runtime.NoPythonImplementationError(
            "ocr health check documents are resolved by the Rust extension, which is not available"
        )
    return native(model, custom_llm_provider)


def _provider_base_model(custom_llm_provider: str, model: str) -> str | None:
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    try:
        model_info: Final = ProviderConfigManager.get_provider_model_info(
            model=None, provider=LlmProviders(custom_llm_provider)
        )
        return None if model_info is None else model_info.get_base_model(model)
    except (ValueError, NotImplementedError):
        return None


def _is_route_segment(custom_llm_provider: str, segment: str, model_after_segment: str) -> bool:
    if custom_llm_provider == "bedrock":
        from litellm.llms.bedrock.common_utils import get_all_bedrock_regions

        return segment in BEDROCK_ANY_MODEL_ROUTES or segment in get_all_bedrock_regions()
    base_model: Final = _provider_base_model(custom_llm_provider, f"{segment}/{model_after_segment}")
    return base_model is not None and not base_model.startswith(f"{segment}/")


def _wildcard_route(wildcard: str, custom_llm_provider: str) -> tuple[str, str, re.Pattern[str]]:
    from litellm.litellm_core_utils.pattern_match_deployments import PatternMatchRouter

    provider_prefix: Final = f"{custom_llm_provider}/"
    segments: Final = wildcard.removeprefix(provider_prefix).split("/")
    route_segments: Final = tuple(
        itertools.takewhile(
            lambda segment_index: _is_route_segment(
                custom_llm_provider, segments[segment_index], "/".join(segments[segment_index + 1 :])
            ),
            range(len(segments) - 1),
        )
    )
    route_prefix: Final = "".join(f"{segments[segment_index]}/" for segment_index in route_segments)
    model_regex: Final = re.compile(PatternMatchRouter().pattern_to_regex("/".join(segments[len(route_segments) :])))
    return provider_prefix, route_prefix, model_regex


def _cost_map_chat_row(model: str, custom_llm_provider: str) -> bool:
    return any(cost_map_entry(name).get("mode") == "chat" for name in (model, f"{custom_llm_provider}/{model}"))


def wildcard_serves_only_models_priced_per_clip(wildcard: str, custom_llm_provider: str) -> bool:
    from litellm.utils import bundled_provider_models

    provider_prefix, _, model_regex = _wildcard_route(wildcard, custom_llm_provider)
    served: Final = tuple(
        model
        for model in bundled_provider_models(custom_llm_provider)
        if model_regex.fullmatch(model.removeprefix(provider_prefix)) and _cost_map_chat_row(model, custom_llm_provider)
    )
    return bool(served) and all(_priced_per_generated_clip(model, custom_llm_provider) for model in served)


def wildcard_health_check_models(wildcard: str, custom_llm_provider: str) -> tuple[str, ...]:
    from litellm.litellm_core_utils.llm_request_utils import rank_chat_models_from_llm_provider

    provider_prefix, route_prefix, model_regex = _wildcard_route(wildcard, custom_llm_provider)
    ranked_model_ids: Final = tuple(
        (ranked_model.model.removeprefix(provider_prefix), ranked_model)
        for ranked_model in rank_chat_models_from_llm_provider(custom_llm_provider)
    )
    unbilled_model_ids: Final = tuple(
        ranked for ranked in ranked_model_ids if not _priced_per_generated_clip(ranked[1].model, custom_llm_provider)
    )
    served_unbilled: Final = tuple(ranked for ranked in unbilled_model_ids if model_regex.fullmatch(ranked[0]))
    served_model_ids: Final = sorted(
        served_unbilled or (ranked for ranked in ranked_model_ids if model_regex.fullmatch(ranked[0])),
        key=lambda ranked: (ranked[1].is_past_deprecation_date, ranked[1].route_rank, ranked[1].cost, ranked[0]),
    )
    served_probes: Final = itertools.islice(
        dict.fromkeys(f"{provider_prefix}{route_prefix}{model_id}" for model_id, _ in served_model_ids),
        WILDCARD_HEALTH_CHECK_SERVED_MODEL_COUNT,
    )
    provider_probes: Final = (
        f"{provider_prefix}{model_id}"
        for model_id, _ in unbilled_model_ids[:WILDCARD_HEALTH_CHECK_PROVIDER_MODEL_COUNT]
    )
    return tuple(dict.fromkeys((*served_probes, *provider_probes)))


class HealthCheckHelpers:
    @staticmethod
    async def ahealth_check_wildcard_models(
        model: str,
        custom_llm_provider: str,
        model_params: dict[str, object],
        litellm_logging_obj: "Logging",
    ) -> dict[str, object]:
        from litellm import acompletion

        probe_models: Final = wildcard_health_check_models(wildcard=model, custom_llm_provider=custom_llm_provider)
        if len(probe_models) == 0:
            raise Exception(
                f"Unable to health check wildcard model {model} for provider {custom_llm_provider}: the cost map has "
                "no chat model for this provider. Set model_info.health_check_model to a model this wildcard serves"
            )
        model_params["model"] = probe_models[0]
        model_params["litellm_logging_obj"] = litellm_logging_obj
        model_params["fallbacks"] = list(probe_models[1:]) or None
        model_params["max_tokens"] = model_params.get("max_tokens", 16)  # GPT-5 models require max_output_tokens >= 16
        await acompletion(**model_params)
        return {}

    @staticmethod
    def update_model_params_with_health_check_tracking_information(
        model_params: dict[str, object],
    ) -> dict[str, object]:
        """
        Updates the health check model params with tracking information.

        The following is added at this stage:
            1. `tags`: This helps identify health check calls in the DB.
            2. `user_api_key_auth`: This helps identify health check calls in the DB.
                We need this since the DB requires an API Key to track a log in the SpendLogs Table
        """
        from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
        from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

        _metadata_variable_name: Final = "litellm_metadata"
        litellm_metadata: Final[Mapping[str, object]] = {
            **HealthCheckHelpers._get_metadata_for_health_check_call(),
            "model_info": TypeAdapter(dict[str, object]).validate_python(model_params).get("model_info") or {},
        }
        model_params[_metadata_variable_name] = litellm_metadata
        model_params = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
            data=model_params,
            user_api_key_dict=UserAPIKeyAuth.get_litellm_internal_health_check_user_api_key_auth(),
            _metadata_variable_name=_metadata_variable_name,
        )
        return model_params

    _update_model_params_with_health_check_tracking_information = (
        update_model_params_with_health_check_tracking_information
    )

    @staticmethod
    def _get_metadata_for_health_check_call():
        """
        Returns the metadata for the health check call.
        """
        from litellm.constants import LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME

        return {
            "tags": [LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME],
        }

    @staticmethod
    async def _batch_health_check(
        custom_llm_provider: str,
        model_params: dict[str, object],
        filtered_model_params: dict,
    ) -> object:
        """
        Health check for batch mode.

        Calls list_batches for providers that support it. For all other providers (e.g. bedrock)
        the batch API surface doesn't include list_batches, so we fall back to acompletion to
        verify connectivity and credential validity instead.
        """
        import litellm

        logging_obj: Final = filtered_model_params.get("litellm_logging_obj")
        if logging_obj is not None:
            api_base: Final = filtered_model_params.get("api_base")
            logging_obj.update_from_kwargs(
                kwargs=filtered_model_params,
                model=filtered_model_params.get("model"),
                user=None,
                optional_params={},
                litellm_params={"api_base": api_base} if api_base else None,
            )

        if custom_llm_provider not in LIST_BATCHES_SUPPORTED_PROVIDERS:
            return await litellm.acompletion(**model_params)
        return await litellm.alist_batches(**{**filtered_model_params, "custom_llm_provider": custom_llm_provider})

    @staticmethod
    async def _interactions_health_check(
        create_interaction: Callable[..., Awaitable[object]], params: Mapping[str, object]
    ) -> object:
        return await create_interaction(**params)

    @staticmethod
    async def _image_generation_health_check(
        image_request: Callable[[], Awaitable[_ImageAnswer]],
    ) -> "_ImageAnswer | ImageResponse":
        import litellm
        from litellm.llms.gemini.empty_image_response import ImageRefusalError, UnservedImageError

        try:
            return await image_request()
        except (ImageRefusalError, UnservedImageError):
            return litellm.ImageResponse()

    @staticmethod
    async def _image_edit_health_check(
        edit_request: Callable[[], Awaitable[_ImageAnswer]],
    ) -> "_ImageAnswer | ImageResponse":
        import litellm

        try:
            return await HealthCheckHelpers._image_generation_health_check(edit_request)
        except litellm.BadRequestError as e:
            if isinstance(e, litellm.ContentPolicyViolationError) or "moderation_blocked" in str(e):
                return litellm.ImageResponse()
            raise

    @staticmethod
    def get_mode_handlers(
        model: str,
        custom_llm_provider: str,
        model_params: dict,
        prompt: str | None = None,
        input: Sequence[object] | None = None,
    ) -> dict[
        Literal[
            "chat",
            "completion",
            "embedding",
            "audio_speech",
            "audio_transcription",
            "image_generation",
            "image_edit",
            "video_generation",
            "rerank",
            "realtime",
            "batch",
            "responses",
            "interactions",
            "anthropic_messages",
            "ocr",
            "decisions",
            "extraction",
        ],
        Callable[[], Awaitable[object]],
    ]:
        """
        Returns a dictionary of mode handlers for health check calls.

        Mode Handlers are Callables that need to be run for execution of the health check call.

        Args:
            model: The model name
            custom_llm_provider: The LLM provider
            model_params: The model parameters
            prompt: Optional prompt for health check
            input: Optional input for health check

        Returns:
            Dictionary mapping mode names to their handler functions
        """
        import litellm
        from litellm.litellm_core_utils.audio_utils.utils import (
            get_audio_file_for_health_check,
        )
        from litellm.litellm_core_utils.health_check_utils import (
            DECISIONS_CALL_PARAMS,
            EXTRACTION_CALL_PARAMS,
            _filter_model_params,
        )
        from litellm.realtime_api.main import realtime_health_check

        typed_params: Final = as_str_mapping(model_params) or {}
        return {
            "chat": lambda: litellm.acompletion(
                **model_params,
            ),
            "completion": lambda: litellm.atext_completion(
                **_filter_model_params(model_params=model_params),
                prompt=prompt or "test",
            ),
            "embedding": lambda: litellm.aembedding(
                **_filter_model_params(model_params=model_params),
                input=input or ["test"],
            ),
            "audio_speech": lambda: litellm.aspeech(
                **{
                    "voice": "alloy",
                    **_filter_model_params(model_params=model_params),
                    "stream": False,
                },
                input=prompt or "test",
            ),
            "audio_transcription": lambda: litellm.atranscription(
                **_filter_model_params(model_params=model_params),
                file=get_audio_file_for_health_check(),
            ),
            "image_generation": lambda: HealthCheckHelpers._image_generation_health_check(
                image_request=lambda: litellm.aimage_generation(
                    **_filter_model_params(model_params=model_params),
                    prompt=prompt,
                ),
            ),
            "image_edit": lambda: HealthCheckHelpers._image_edit_health_check(
                edit_request=lambda: litellm.aimage_edit(
                    **_filter_model_params(model_params=model_params),
                    image=get_image_file_for_health_check(),
                    prompt=IMAGE_EDIT_HEALTH_CHECK_PROMPT,
                ),
            ),
            "video_generation": lambda: litellm.avideo_generation(
                **_filter_model_params(model_params=model_params),
                prompt=prompt or "test video generation",
            ),
            "rerank": lambda: litellm.arerank(
                **_filter_model_params(model_params=model_params),
                query=prompt or "",
                documents=["my sample text"],
            ),
            "realtime": lambda: realtime_health_check(
                model=model,
                custom_llm_provider=custom_llm_provider,
                api_base=str_param(typed_params, "api_base"),
                api_key=str_param(typed_params, "api_key"),
                api_version=str_param(typed_params, "api_version"),
                model_params=typed_params,
            ),
            "batch": lambda: HealthCheckHelpers._batch_health_check(
                custom_llm_provider=custom_llm_provider,
                model_params=model_params,
                filtered_model_params=_filter_model_params(model_params=model_params),
            ),
            "responses": lambda: litellm.aresponses(
                **responses_health_check_params(model_params),
                input=prompt or "test",
            ),
            "interactions": lambda: HealthCheckHelpers._interactions_health_check(
                create_interaction=litellm.interactions.acreate,
                params=interactions_health_check_params(typed_params),
            ),
            "anthropic_messages": lambda: litellm.anthropic_messages(
                **{
                    "max_tokens": ANTHROPIC_MESSAGES_HEALTH_CHECK_MAX_TOKENS,
                    "messages": [{"role": "user", "content": prompt or "test"}],
                    **model_params,
                }
            ),
            "ocr": lambda: litellm.aocr(
                **_filter_model_params(model_params=model_params),
                document=_ocr_health_check_document(model=model, custom_llm_provider=custom_llm_provider),
            ),
            "decisions": lambda: litellm.asystemone(
                **DECISIONS_CALL_PARAMS.validate_python(
                    {
                        "state": prompt or "health check",
                        "questions": _decisions_health_check_questions(
                            model=model, custom_llm_provider=custom_llm_provider
                        ),
                        **_filter_model_params(model_params=model_params),
                    }
                )
            ),
            "extraction": lambda: litellm.aextraction(
                **EXTRACTION_CALL_PARAMS.validate_python(
                    {
                        "state": prompt or "health check",
                        "fields": EXTRACTION_HEALTH_CHECK_FIELDS,
                        **_filter_model_params(model_params=model_params),
                    }
                )
            ),
        }
