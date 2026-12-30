from __future__ import annotations

import re
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias

from pydantic import ConfigDict, TypeAdapter, ValidationError

from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.utils import CallTypes, CallTypesLiteral

from ..base_utils import BaseLLMModelInfo

if TYPE_CHECKING:
    from httpx import URL, Headers, Response

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import AllMessageValues, ResponsesAPIResponse, ResponsesTerminalEvent
    from litellm.types.rerank import RerankResponse
    from litellm.types.utils import CostResponseTypes, StandardPassThroughResponseObject

    from ..chat.transformation import BaseLLMException
    from ..ocr.transformation import OCRResponse

    LoggedRelayResponse: TypeAlias = CostResponseTypes | RerankResponse | ResponsesAPIResponse | ResponsesTerminalEvent


RELAYED_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])
_DECODED_JSON: Final = TypeAdapter(object)
_NO_RESPONSE_HEADERS: Final[Mapping[str, str]] = MappingProxyType({})


class PassthroughMetadata(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    model_group: str = ""


def model_group_from(litellm_params: Mapping[str, object]) -> str:
    try:
        return PassthroughMetadata.model_validate(litellm_params.get("litellm_metadata")).model_group
    except ValidationError:
        return ""


def strip_leading_model_segment(endpoint: str, model_names: tuple[str, ...]) -> str:
    path: Final = endpoint.lstrip("/")
    for model_name in model_names:
        if not model_name:
            continue
        if path == model_name:
            return ""
        if path.startswith(f"{model_name}/"):
            return path[len(model_name) + 1 :]
    return path


def replace_path_segment(endpoint: str, segment: str, replacement: str) -> str:
    bounded_segment: Final = re.compile(rf"(?<![^/]){re.escape(segment)}(?![^/:])")
    return bounded_segment.sub(lambda _: replacement, endpoint)


def relayed_json_object(httpx_response: Response) -> Mapping[str, object] | None:
    if httpx_response.status_code != 200:
        return None
    try:
        return RELAYED_JSON_OBJECT.validate_python(httpx_response.json())
    except (ValueError, ValidationError):
        return None


def relayed_body(httpx_response: Response) -> str | dict[str, object]:
    try:
        body: Final = _DECODED_JSON.validate_python(httpx_response.json())
    except ValueError:
        return httpx_response.text
    return body if isinstance(body, dict) else httpx_response.text


@dataclass(frozen=True, slots=True)
class RelayShape:
    path_suffix: str
    call_type: CallTypes
    parse: Callable[[Mapping[str, object]], LoggedRelayResponse]
    admitted_request: Callable[[Mapping[str, object]], Mapping[str, object]] | None = None


@dataclass(frozen=True, slots=True)
class RelayAdmission:
    call_type: CallTypesLiteral
    request: Mapping[str, object]


_CALL_TYPE: Final[TypeAdapter[CallTypesLiteral]] = TypeAdapter(CallTypesLiteral)


def _relayed_call_type(endpoint: str) -> CallTypesLiteral:
    relayed_path: Final = f"/{endpoint.strip('/')}"
    if relayed_path.endswith("/chat/completions"):
        return "allm_passthrough_route"
    if relayed_path.endswith("/completions"):
        return "atext_completion"
    if relayed_path.endswith("/embeddings"):
        return "aembedding"
    return "allm_passthrough_route"


def default_relay_admission(endpoint: str, request_data: Mapping[str, object]) -> RelayAdmission:
    return RelayAdmission(_relayed_call_type(endpoint), request_data)


def relay_shape(shapes: Sequence[RelayShape], endpoint: str) -> RelayShape | None:
    relayed_path: Final = f"/{endpoint.strip('/')}"
    return next((candidate for candidate in shapes if relayed_path.endswith(candidate.path_suffix)), None)


def relay_admission(
    shapes: Sequence[RelayShape], endpoint: str, request_data: Mapping[str, object]
) -> RelayAdmission | None:
    shape: Final = relay_shape(shapes, endpoint)
    if shape is None or shape.admitted_request is None:
        return None
    return RelayAdmission(_CALL_TYPE.validate_python(shape.call_type.value), shape.admitted_request(request_data))


def logged_relay_shape(
    shapes: Sequence[RelayShape], httpx_response: Response, logging_obj: LiteLLMLoggingObj, endpoint: str
) -> LoggedRelayResponse | None:
    shape: Final = relay_shape(shapes, endpoint)
    body: Final = relayed_json_object(httpx_response) if shape else None
    if shape is None or body is None:
        return None
    try:
        parsed: Final = shape.parse(body)
    except ValidationError:
        return None
    logging_obj.call_type = shape.call_type.value
    return parsed


class PassthroughStreamCollector(Protocol):
    """Consumes relayed stream bytes as they arrive and builds the response logged for spend tracking."""

    def add(self, chunk: bytes) -> None: ...

    def build_logged_response(self, litellm_logging_obj: LiteLLMLoggingObj) -> LoggedRelayResponse | None: ...


class RawBytesStreamCollector:
    def __init__(
        self, provider_config: BasePassthroughConfig, model: str, custom_llm_provider: str, endpoint: str
    ) -> None:
        self._provider_config = provider_config
        self._model = model
        self._custom_llm_provider = custom_llm_provider
        self._endpoint = endpoint
        self._raw_bytes: list[bytes] = []  # mutable-ok: instance buffer for streaming chunks

    def add(self, chunk: bytes) -> None:
        self._raw_bytes.append(chunk)

    def build_logged_response(self, litellm_logging_obj: LiteLLMLoggingObj) -> LoggedRelayResponse | None:
        all_chunks: Final = self._provider_config.convert_raw_bytes_to_str_lines(self._raw_bytes)
        return self._provider_config.handle_logging_collected_chunks(
            all_chunks=all_chunks,
            litellm_logging_obj=litellm_logging_obj,
            model=self._model,
            custom_llm_provider=self._custom_llm_provider,
            endpoint=self._endpoint,
        )


@dataclass(frozen=True, slots=True)
class LoggedPassthroughRequest:
    messages: tuple[AllMessageValues, ...]
    model_parameters: Mapping[str, object]


class BasePassthroughConfig(BaseLLMModelInfo):
    @abstractmethod
    def is_streaming_request(self, endpoint: str, request_data: dict[str, object]) -> bool:
        """
        Check if the request is a streaming request
        """

    def logged_request(self, endpoint: str, request_data: Mapping[str, object]) -> LoggedPassthroughRequest | None:
        """The prompt and settings of a provider-native request body, for providers whose body shape is known."""
        return None

    def price_region(
        self, model: str, endpoint: str, api_base: str | None, litellm_params: Mapping[str, object]
    ) -> str | None:
        return None

    def format_url(
        self,
        endpoint: str,
        base_target_url: str,
        request_query_params: Mapping[str, object] | None,
    ) -> URL:
        """
        Helper function to add query params to the url
        Args:
            endpoint: str - the endpoint to add to the url
            base_target_url: str - the base url to add the endpoint to
            request_query_params: Optional[dict] - the query params to add to the url
        Returns:
            httpx.URL - the formatted url
        """
        from urllib.parse import urlencode

        import httpx

        base: Final = base_target_url.rstrip("/")
        endpoint = endpoint.lstrip("/")
        full_url: Final = f"{base}/{endpoint}"

        url = httpx.URL(full_url)

        if request_query_params:
            url = url.copy_with(query=urlencode(request_query_params).encode("ascii"))

        return url

    @abstractmethod
    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        endpoint: str,
        request_query_params: dict[str, object] | None,
        litellm_params: dict[str, object],
    ) -> tuple[URL, str]:
        """
        Get the complete url for the request
        Returns:
            - complete_url: URL - the complete url for the request
            - base_target_url: str - the base url to add the endpoint to. Useful for auth headers.
        """

    def sign_request(
        self,
        headers: dict[str, str],
        litellm_params: dict[str, object],
        request_data: dict[str, object] | None,
        api_base: str,
        model: str | None = None,
    ) -> tuple[dict[str, str], bytes | None]:
        """
        Some providers like Bedrock require signing the request. The sign request funtion needs access to `request_data` and `complete_url`
        Args:
            headers: dict
            optional_params: dict
            request_data: dict - the request body being sent in http request
            api_base: str - the complete url being sent in http request
        Returns:
            dict - the signed headers

        Update the headers with the signed headers in this function. The return values will be sent as headers in the http request.
        """
        return headers, None

    def get_error_class(self, error_message: str, status_code: int, headers: dict | Headers) -> BaseLLMException:
        from litellm.llms.base_llm.chat.transformation import BaseLLMException

        return BaseLLMException(status_code=status_code, message=error_message, headers=headers)

    def logging_non_streaming_response(
        self,
        model: str,
        custom_llm_provider: str,
        httpx_response: Response,
        request_data: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        endpoint: str,
    ) -> LoggedRelayResponse | OCRResponse | StandardPassThroughResponseObject | None:
        pass

    def handle_logging_collected_chunks(
        self,
        all_chunks: list[str],
        litellm_logging_obj: LiteLLMLoggingObj,
        model: str,
        custom_llm_provider: str,
        endpoint: str,
    ) -> LoggedRelayResponse | None:
        return None

    def create_stream_collector(
        self,
        model: str,
        custom_llm_provider: str,
        endpoint: str,
        *,
        response_headers: Mapping[str, str] = _NO_RESPONSE_HEADERS,
        base_model: str | None = None,
    ) -> PassthroughStreamCollector:
        return RawBytesStreamCollector(
            provider_config=self, model=model, custom_llm_provider=custom_llm_provider, endpoint=endpoint
        )

    def _convert_raw_bytes_to_str_lines(self, raw_bytes: list[bytes]) -> list[str]:
        """
        Converts a list of raw bytes into a list of string lines, similar to aiter_lines()

        Args:
            raw_bytes: List of bytes chunks from aiter.bytes()

        Returns:
            List of string lines, with each line being a complete data: {} chunk
        """
        # Combine all bytes and decode to string
        combined_str: Final = b"".join(raw_bytes).decode("utf-8")

        # Split by newlines and filter out empty lines
        lines: Final = [line.strip() for line in combined_str.split("\n") if line.strip()]

        return lines

    def convert_raw_bytes_to_str_lines(
        self,
        raw_bytes: list[bytes],  # mutable-ok: mirrors override contract
    ) -> list[str]:  # mutable-ok: mirrors override contract
        return self._convert_raw_bytes_to_str_lines(raw_bytes)
