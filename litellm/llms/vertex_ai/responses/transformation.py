import json
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from urllib.parse import urlparse

import httpx
from pydantic import JsonValue, TypeAdapter

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.url_utils import encode_url_path_segment
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.llms.vertex_ai.common_utils import get_vertex_base_url
from litellm.llms.vertex_ai.responses.muse import (
    MUSE_PUBLISHER,
    NO_NAMESPACES,
    is_vertex_muse_model,
    namespaced_call,
    namespaced_event,
    sent_namespaces,
)
from litellm.llms.vertex_ai.responses.openai_models import OPENAI_PUBLISHER, is_vertex_openai_responses_model
from litellm.llms.vertex_ai.responses.publisher import FIELDS, OBJECTS, VertexResponsesPublisher
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase, graft_default_vertex_path
from litellm.types.llms.openai import ResponseInputParam, ResponsesAPIResponse, ResponsesAPIStreamingResponse
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging

_PARAM_NAMES: Final = TypeAdapter(tuple[str, ...])
_CREDENTIALS: Final[TypeAdapter[str | Mapping[str, JsonValue] | None]] = TypeAdapter(
    str | Mapping[str, JsonValue] | None
)
_AUTH: Final = VertexBase()
_VERTEX_LOCATION_PATH: Final = re.compile(r".*/projects/[^/]+/locations/[^/]+")
_API_BASE_LOCATION: Final = re.compile(r"/projects/[^/]+/locations/([^/]+)")


def vertex_responses_publisher(model: str | None) -> VertexResponsesPublisher | None:
    if is_vertex_muse_model(model):
        return MUSE_PUBLISHER
    if is_vertex_openai_responses_model(model):
        return OPENAI_PUBLISHER
    return None


def serves_vertex_responses(model: str | None) -> bool:
    return vertex_responses_publisher(model) is not None


def api_base_vertex_location(api_base: object) -> str | None:
    if not isinstance(api_base, str):
        return None
    location_path: Final = _API_BASE_LOCATION.search(urlparse(api_base).path)
    return None if location_path is None else location_path.group(1)


def served_vertex_responses_location(model: str | None, requested_location: str | None) -> str | None:
    publisher: Final = vertex_responses_publisher(model)
    return None if publisher is None else publisher.served_location(requested_location)


def _with_path_suffix(url: str, suffix: str) -> str:
    parsed_url: Final = httpx.URL(url)
    return str(parsed_url.copy_with(path=parsed_url.path.rstrip("/") + suffix))


class VertexAIResponsesAPIConfig(OpenAIResponsesAPIConfig):
    def __init__(self, publisher: VertexResponsesPublisher, vertex_auth: VertexBase | None = None) -> None:
        super().__init__()
        self._publisher: Final = publisher
        self._vertex_auth: Final = vertex_auth or _AUTH

    @classmethod
    def for_model(cls, model: str | None) -> "VertexAIResponsesAPIConfig | None":
        publisher: Final = vertex_responses_publisher(model)
        return None if publisher is None else cls(publisher)

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.VERTEX_AI

    def supports_native_file_search(self) -> bool:
        return False

    def supports_native_websocket(self) -> bool:
        return False

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: base API requires a list return
        names: Final = _PARAM_NAMES.validate_python(
            super().get_supported_openai_params(  # pyright: ignore[reportUnknownMemberType]  # legacy list is untyped
                model
            )
        )
        return [name for name in names if name not in self._publisher.unsupported_params]

    def _access_token(self, params: Mapping[str, object]) -> tuple[str, str]:
        fields: Final = dict(params)
        credentials: Final = _CREDENTIALS.validate_python(
            VertexBase.safe_get_vertex_ai_credentials(  # pyright: ignore[reportUnknownMemberType]  # untyped bag
                fields
            )
        )
        return self._vertex_auth.ensure_access_token(
            credentials=json.dumps(dict(credentials)) if isinstance(credentials, Mapping) else credentials,
            project_id=VertexBase.safe_get_vertex_ai_project(  # pyright: ignore[reportUnknownMemberType]  # untyped bag
                fields
            ),
            custom_llm_provider="vertex_ai",
        )

    def validate_environment(
        self, headers: Mapping[str, str], model: str, litellm_params: GenericLiteLLMParams | None
    ) -> dict[str, str]:  # mutable-ok: Responses handler mutates the returned headers
        params: Final = litellm_params or GenericLiteLLMParams()
        token, _ = self._access_token(FIELDS.validate_python(params.model_dump()))
        return {**headers, "Content-Type": "application/json", "Authorization": f"Bearer {token}"}

    def get_complete_url(self, api_base: str | None, litellm_params: Mapping[str, object]) -> str:
        project: Final = (
            VertexBase.safe_get_vertex_ai_project(  # pyright: ignore[reportUnknownMemberType]  # untyped bag
                dict(litellm_params)
            )
            or self._access_token(litellm_params)[1]
        )
        explicit_location: Final = VertexBase.explicit_vertex_ai_location(litellm_params)
        location: Final = self._publisher.served_location(explicit_location)
        env_location: Final = (
            None if explicit_location is not None else VertexBase.safe_get_vertex_ai_location(MappingProxyType({}))
        )
        names_its_location: Final = api_base_vertex_location(api_base) is not None
        if (
            env_location is not None
            and not names_its_location
            and self._publisher.serving_location(env_location) is None
        ):
            verbose_logger.warning(
                "Vertex AI serves %s publisher models from %s only, so VERTEXAI_LOCATION=%s is served from %s",
                self._publisher.name,
                " and ".join(self._publisher.locations),
                env_location,
                location,
            )
        responses_path: Final = f"{self._publisher.path}/responses"
        default_url: Final = (
            f"{get_vertex_base_url(location)}/v1/projects/{encode_url_path_segment(project)}"
            f"/locations/{location}{responses_path}"
        )
        if not api_base:
            return default_url
        parsed_api_base: Final = urlparse(api_base)
        api_base_path: Final = parsed_api_base.path.rstrip("/")
        if api_base_path.endswith(responses_path):
            return api_base
        if api_base_path.endswith(self._publisher.path):
            return parsed_api_base._replace(path=api_base_path + "/responses").geturl()
        location_path: Final = _VERTEX_LOCATION_PATH.match(api_base_path)
        if location_path is not None:
            return parsed_api_base._replace(path=location_path.group() + responses_path).geturl()
        if api_base_path.endswith(("/v1", "/v1beta1")):
            return graft_default_vertex_path(api_base, default_url)
        return parsed_api_base._replace(path=api_base_path + urlparse(default_url).path).geturl()

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: GenericLiteLLMParams,
    ) -> Mapping[str, object]:
        merged: Final = super().transform_extra_body(extra_body, request, model, litellm_params)
        return {key: value for key, value in merged.items() if key != "model"}

    def transform_responses_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        response_api_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, str],
    ) -> dict[str, object]:  # mutable-ok: Responses handler mutates the returned request
        checked_params: Final = self._publisher.checked_params(
            model, response_api_optional_request_params, litellm_params
        )
        request: Final = FIELDS.validate_python(
            super().transform_responses_api_request(  # pyright: ignore[reportUnknownMemberType]  # untyped bags
                model, input, dict(checked_params), litellm_params, dict(headers)
            )
        )
        return {**request, "model": self._publisher.bare_model(model), **self._publisher.fixed_fields}

    def transform_compact_response_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        response_api_optional_request_params: dict[str, object],  # mutable-ok: base API passes a dict
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base API passes a dict
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: base API returns a dict body
        if not self._publisher.serves_compaction:
            return super().transform_compact_response_api_request(  # pyright: ignore[reportUnknownMemberType]  # untyped bags
                model, input, response_api_optional_request_params, api_base, litellm_params, headers
            )
        checked_params: Final = self._publisher.checked_params(
            model, response_api_optional_request_params, litellm_params
        )
        url, data = super().transform_compact_response_api_request(  # pyright: ignore[reportUnknownMemberType]  # untyped bags
            model, input, dict(checked_params), api_base, litellm_params, headers
        )
        return url, {**data, "model": self._publisher.bare_model(model)}

    def transform_get_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base API passes a dict
    ) -> tuple[str, dict[str, str]]:  # mutable-ok: base API returns a dict body
        return _with_path_suffix(api_base, f"/{encode_url_path_segment(response_id, field_name='response_id')}"), {}

    def transform_delete_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: base API passes a dict
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: base API returns a dict body
        return _with_path_suffix(api_base, f"/{encode_url_path_segment(response_id, field_name='response_id')}"), {}

    def transform_response_api_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "Logging",
    ) -> ResponsesAPIResponse:
        namespaces: Final = sent_namespaces(logging_obj) if self._publisher.splits_namespaced_calls else NO_NAMESPACES
        response: Final = super().transform_response_api_response(model, raw_response, logging_obj)
        if not namespaces:
            return response
        return response.model_copy(
            update={"output": [namespaced_call(item, namespaces) for item in OBJECTS.validate_python(response.output)]}
        )

    def transform_streaming_response(
        self,
        model: str,
        parsed_chunk: Mapping[str, object],
        logging_obj: "Logging",
    ) -> ResponsesAPIStreamingResponse:
        carries_items: Final = self._publisher.splits_namespaced_calls and (
            "item" in parsed_chunk or "response" in parsed_chunk
        )
        namespaces: Final = sent_namespaces(logging_obj) if carries_items else NO_NAMESPACES
        chunk: Final = dict(namespaced_event(parsed_chunk, namespaces) if namespaces else parsed_chunk)
        return super().transform_streaming_response(  # pyright: ignore[reportUnknownMemberType]  # untyped dict
            model, chunk, logging_obj
        )
