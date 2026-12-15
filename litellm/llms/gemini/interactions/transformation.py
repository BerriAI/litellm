"""
Google AI Studio Interactions API configuration.

Per OpenAPI spec (https://ai.google.dev/static/api/interactions.openapi.json):
- Create: POST https://generativelanguage.googleapis.com/{api_version}/interactions
- Get: GET https://generativelanguage.googleapis.com/{api_version}/interactions/{interaction_id}
- Delete: DELETE https://generativelanguage.googleapis.com/{api_version}/interactions/{interaction_id}

Requests use Api-Revision 2026-05-20 (`steps` schema).
"""

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Final, Protocol, TypeAlias

import httpx
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    drops_unsupported_params,
    has_attributes,
    process_response_headers,
    str_param,
    without,
)
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, join_api_base
from litellm.llms.base_llm.interactions.transformation import BaseInteractionsAPIConfig
from litellm.llms.base_llm.unparseable_response import unparseable_response_message
from litellm.llms.gemini.common_utils import GeminiError, GeminiModelInfo
from litellm.types.interactions import (
    CancelInteractionResult,
    DeleteInteractionResult,
    InteractionInput,
    InteractionsAPIOptionalRequestParams,
    InteractionsAPIResponse,
    InteractionsAPIStreamingResponse,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


_JsonObject: TypeAlias = dict[str, object]


def _has_agent_config_type(agent_config: object) -> bool:
    match agent_config:
        case {"type": str()}:
            return True
        case _:
            return False


class _InteractionPayload(TypedDict, total=False):
    """JSON body of an Interactions API interaction, keyed as ``InteractionsAPIResponse`` fields."""

    id: ReadOnly[str | None]
    object: ReadOnly[str | None]
    model: ReadOnly[str | None]
    agent: ReadOnly[str | None]
    status: ReadOnly[str | None]
    created: ReadOnly[str | None]
    updated: ReadOnly[str | None]
    outputs: ReadOnly[list[_JsonObject] | None]
    steps: ReadOnly[list[_JsonObject] | None]
    usage: ReadOnly[_JsonObject | None]


class _CancelPayload(TypedDict, total=False):
    """JSON body of an Interactions API cancel response."""

    id: ReadOnly[str | None]
    status: ReadOnly[str | None]


class _InteractionPayloadSource(Protocol):
    """An Interactions API HTTP response, read for the interaction body it decodes to."""

    def json(self) -> _InteractionPayload: ...


class _CancelPayloadSource(Protocol):
    """An Interactions API cancel HTTP response, read for the body it decodes to."""

    def json(self) -> _CancelPayload: ...


class _ImageConfigItems(Protocol):
    def keys(self) -> Iterable[str]: ...

    def __getitem__(self, key: str, /) -> object: ...


def _image_config_items(image_config: object) -> _ImageConfigItems:
    if has_attributes(image_config, _ImageConfigItems, "keys"):
        return image_config
    raise TypeError(f"'{type(image_config).__name__}' object is not a mapping")


def _interaction_body(response: _InteractionPayloadSource) -> _InteractionPayload:
    """Decode the body of an Interactions API interaction response."""
    return response.json()


def _cancel_body(response: _CancelPayloadSource) -> _CancelPayload:
    """Decode the body of an Interactions API cancel response."""
    return response.json()


class GoogleAIStudioInteractionsConfig(BaseInteractionsAPIConfig):
    """
    Configuration for Google AI Studio Interactions API.

    Minimal config - we follow the OpenAPI spec directly with no transformation.
    """

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.GEMINI

    @property
    def api_version(self) -> str:
        return "v1beta"

    def get_supported_params(self, model: str) -> list[str]:
        """Per OpenAPI spec CreateModelInteractionParams."""
        return [
            "model",
            "agent",
            "agent_config",
            "input",
            "tools",
            "system_instruction",
            "generation_config",
            "stream",
            "store",
            "background",
            "environment",
            "response_modalities",
            "response_format",
            "response_mime_type",
            "previous_interaction_id",
            "continuation_token",
        ]

    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        litellm_params: GenericLiteLLMParams | None,
    ) -> dict[str, str]:
        """Google AI Studio uses x-goog-api-key header for authentication."""
        headers = headers or {}
        headers["Content-Type"] = "application/json"
        if litellm_params:
            api_key: Final = GeminiModelInfo.get_api_key(str_param(litellm_params, "api_key"))
            if api_key:
                headers["x-goog-api-key"] = api_key

        headers["Api-Revision"] = "2026-05-20"

        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        model: str | None,
        agent: str | None = None,
        litellm_params: dict | None = None,
        stream: bool | None = None,
    ) -> str:
        """POST /{api_version}/interactions"""
        litellm_params = litellm_params or {}
        api_base = GeminiModelInfo.get_api_base(api_base)
        api_key: Final = GeminiModelInfo.get_api_key(litellm_params.get("api_key"))

        if not api_key:
            raise ValueError("Google API key is required. Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable.")

        collection_url: Final = join_api_base(api_base, f"{self.api_version}/interactions")
        return f"{collection_url}?alt=sse" if stream else collection_url

    def transform_request(
        self,
        model: str | None,
        agent: str | None,
        input: InteractionInput | None,
        optional_params: InteractionsAPIOptionalRequestParams,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, str],
    ) -> dict[str, object]:
        """
        Build request body per OpenAPI spec.

        - ``response_mime_type`` is folded into ``response_format`` and stripped from
          the body (the field was removed in Api-Revision 2026-05-20).
        - ``generation_config.image_config`` is moved to a ``response_format`` entry
          with ``"type": "image"`` (also removed from generation_config in 2026-05-20).
        """
        request_body: Final[dict[str, object]] = {}

        if agent:
            request_body["agent"] = agent
        elif model:
            request_body["model"] = GeminiModelInfo.get_base_model(model) or model
        else:
            raise ValueError("Either 'model' or 'agent' must be provided")

        # Input
        if input is not None:
            request_body["input"] = input

        optional_keys: Final = [
            "agent_config",
            "tools",
            "system_instruction",
            "stream",
            "store",
            "background",
            "environment",
            "response_modalities",
            "previous_interaction_id",
            "continuation_token",
        ]
        dropped_keys: Final[frozenset[str]] = (
            frozenset({"agent_config"})
            if drops_unsupported_params(litellm_params.get("drop_params"))
            and (not agent or not _has_agent_config_type(optional_params.get("agent_config")))
            else frozenset()
        )
        for key in optional_keys:
            if key not in dropped_keys and optional_params.get(key) is not None:
                request_body[key] = optional_params[key]

        # response_mime_type is removed — fold it into response_format.
        response_format = optional_params.get("response_format")
        response_mime_type: Final = optional_params.get("response_mime_type")

        if (
            response_mime_type
            and not isinstance(response_format, list)
            and (not isinstance(response_format, dict) or "mime_type" not in response_format)
        ):
            # Wrap the legacy schema into the new polymorphic format.
            new_rf: Final[dict[str, object]] = {
                "type": "text",
                "mime_type": response_mime_type,
            }
            if response_format is not None:
                new_rf["schema"] = response_format
            response_format = new_rf

        if response_format is not None:
            request_body["response_format"] = response_format

        # image_config moves out of generation_config into response_format.
        generation_config: object = optional_params.get("generation_config")
        if generation_config is not None:
            image_config = None
            generation_config_mapping: Final = as_str_mapping(generation_config)
            if isinstance(generation_config_mapping, dict):
                image_config = generation_config_mapping.get("image_config")
                generation_config = without(generation_config_mapping, "image_config") or None

            if generation_config is not None:
                request_body["generation_config"] = generation_config

            if image_config is not None:
                # Move image_config to response_format with type=image.
                image_rf: Final[_JsonObject] = {"type": "image", **_image_config_items(image_config)}
                existing_rf: Final = request_body.get("response_format")
                if existing_rf is None:
                    request_body["response_format"] = image_rf
                elif isinstance(existing_rf, list):
                    request_body["response_format"] = [*existing_rf, image_rf]
                else:
                    # Convert single entry to array for multimodal output.
                    request_body["response_format"] = [existing_rf, image_rf]

        return request_body

    def transform_response(
        self,
        model: str | None,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> InteractionsAPIResponse:
        """Parse response - it already matches our response type."""
        try:
            logging_obj.post_call(
                original_response=raw_response.text,
                additional_args={"complete_input_dict": {}},
            )
            raw_json: Final = _interaction_body(raw_response)
        except Exception as e:
            raise GeminiError(
                message=unparseable_response_message(raw_response, e),
                status_code=raw_response.status_code,
                headers=dict(raw_response.headers),
            ) from None

        verbose_logger.debug("Google AI Interactions response: %s", raw_json)

        response: Final = InteractionsAPIResponse(**raw_json)
        response.hidden_params["headers"] = dict(raw_response.headers)
        response.hidden_params["additional_headers"] = process_response_headers(dict(raw_response.headers))

        return response

    def transform_streaming_response(
        self,
        model: str | None,
        parsed_chunk: Mapping[str, object],
        logging_obj: LiteLLMLoggingObj,
    ) -> InteractionsAPIStreamingResponse:
        """Parse streaming chunk."""
        verbose_logger.debug("Google AI Interactions streaming chunk: %s", parsed_chunk)
        return InteractionsAPIStreamingResponse.model_validate(parsed_chunk)

    # GET / DELETE / CANCEL - just build URLs, responses match spec directly

    def transform_get_interaction_request(
        self,
        interaction_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, str],
    ) -> tuple[str, dict[str, object]]:
        """GET /{api_version}/interactions/{interaction_id}"""
        resolved_api_base: Final = GeminiModelInfo.get_api_base(api_base)
        if not GeminiModelInfo.get_api_key(litellm_params.api_key):
            raise ValueError("Google API key is required")
        encoded_interaction_id: Final = encode_url_path_segment(interaction_id, field_name="interaction_id")
        return (
            join_api_base(resolved_api_base, f"{self.api_version}/interactions/{encoded_interaction_id}"),
            {},
        )

    def transform_get_interaction_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> InteractionsAPIResponse:
        if not 200 <= raw_response.status_code < 300:
            raise GeminiError(
                message=raw_response.text,
                status_code=raw_response.status_code,
                headers=dict(raw_response.headers),
            )
        try:
            raw_json: Final = _interaction_body(raw_response)
        except Exception as e:
            raise GeminiError(
                message=unparseable_response_message(raw_response, e),
                status_code=raw_response.status_code,
                headers=dict(raw_response.headers),
            ) from None
        response: Final = InteractionsAPIResponse(**raw_json)
        response.hidden_params["headers"] = dict(raw_response.headers)
        return response

    def transform_delete_interaction_request(
        self,
        interaction_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, str],
    ) -> tuple[str, dict[str, object]]:
        """DELETE /{api_version}/interactions/{interaction_id}"""
        resolved_api_base: Final = GeminiModelInfo.get_api_base(api_base)
        if not GeminiModelInfo.get_api_key(litellm_params.api_key):
            raise ValueError("Google API key is required")
        encoded_interaction_id: Final = encode_url_path_segment(interaction_id, field_name="interaction_id")
        return (
            join_api_base(resolved_api_base, f"{self.api_version}/interactions/{encoded_interaction_id}"),
            {},
        )

    def transform_delete_interaction_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        interaction_id: str,
    ) -> DeleteInteractionResult:
        if 200 <= raw_response.status_code < 300:
            return DeleteInteractionResult(success=True, id=interaction_id)
        raise GeminiError(
            message=raw_response.text,
            status_code=raw_response.status_code,
            headers=dict(raw_response.headers),
        )

    def transform_cancel_interaction_request(
        self,
        interaction_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, str],
    ) -> tuple[str, dict[str, object]]:
        """POST /{api_version}/interactions/{interaction_id}/cancel"""
        resolved_api_base: Final = GeminiModelInfo.get_api_base(api_base)
        if not GeminiModelInfo.get_api_key(litellm_params.api_key):
            raise ValueError("Google API key is required")
        encoded_interaction_id: Final = encode_url_path_segment(interaction_id, field_name="interaction_id")
        return (
            join_api_base(resolved_api_base, f"{self.api_version}/interactions/{encoded_interaction_id}/cancel"),
            {},
        )

    def transform_cancel_interaction_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> CancelInteractionResult:
        try:
            raw_json: Final = _cancel_body(raw_response)
        except Exception as e:
            raise GeminiError(
                message=unparseable_response_message(raw_response, e),
                status_code=raw_response.status_code,
                headers=dict(raw_response.headers),
            ) from None
        return CancelInteractionResult(**raw_json)
