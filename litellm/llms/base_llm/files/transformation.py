from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Union

import httpx
from openai.types.file_deleted import FileDeleted

from litellm.files.types import FileContentStreamingResult
from litellm.types.files import TwoStepFileUploadConfig
from litellm.types.llms.openai import (
    AllMessageValues,
    CreateFileRequest,
    FileContentRequest,
    FileListPage,
    OpenAICreateFileRequestOptionalParams,
    OpenAIFileObject,
)
from litellm.types.utils import LlmProviders, ModelResponse

from ..chat.transformation import BaseConfig

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer
    from litellm.router import Router as _Router
    from litellm.types.llms.openai import HttpxBinaryResponseContent
    from litellm.types.proxy.auth.user_api_key_auth import Span as _Span
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth as _UserAPIKeyAuth

    LiteLLMLoggingObj = _LiteLLMLoggingObj
    Span = _Span
    Router = _Router
    UserAPIKeyAuth = _UserAPIKeyAuth
else:
    LiteLLMLoggingObj = Any
    Span = Any
    Router = Any
    UserAPIKeyAuth = Any


def _routes_nowhere(_model_name: str) -> bool:
    return False


@dataclass(frozen=True, slots=True)
class FileListModelScope:
    model_mapping_keys: frozenset[str]
    routes_stored_model_name: Callable[[str], bool] = _routes_nowhere
    routes_uploaded_model_name: Callable[[str], bool] | None = None

    def holds(self, model_mapping_keys: Iterable[str], stored: bool) -> bool:
        mapped_keys: Final = frozenset(model_mapping_keys)
        return not self.model_mapping_keys.isdisjoint(mapped_keys) or (
            stored and any(map(self.routes_stored_model_name, mapped_keys))
        )


class BaseFileUploadStream(ABC):
    """Re-iterable request body that yields an upload's bytes lazily.

    A provider returns one of these (inside the upload config from
    ``transform_create_file_request``) when the upload body can be produced
    incrementally; the HTTP handler then sends it in bounded chunks instead of
    buffering the whole payload, which is what exhausts memory on large uploads.

    ``iter_bytes`` must return a fresh iterator each call so the body can be
    replayed if the upload is retried.
    """

    @abstractmethod
    def iter_bytes(self) -> Iterator[bytes]: ...


class BaseFilesConfig(BaseConfig):
    @property
    @abstractmethod
    def custom_llm_provider(self) -> LlmProviders:
        pass

    @property
    def file_upload_http_method(self) -> str:
        """
        HTTP method to use for file uploads.
        Override this in provider configs if they need different methods.
        Default is POST (used by most providers like OpenAI, Anthropic).
        S3-based providers like Bedrock should return "PUT".
        """
        return "POST"

    @property
    def serves_uploaded_file_content(self) -> bool:
        return True

    @abstractmethod
    def get_supported_openai_params(self, model: str) -> list[OpenAICreateFileRequestOptionalParams]:
        pass

    def get_complete_file_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        data: CreateFileRequest,
    ):
        return self.get_complete_url(
            api_base=api_base,
            api_key=api_key,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
        )

    @abstractmethod
    def transform_create_file_request(
        self,
        model: str,
        create_file_data: CreateFileRequest,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
    ) -> Union[dict, str, bytes, "TwoStepFileUploadConfig"]:
        """
        Transform OpenAI-style file creation request into provider-specific format.

        Returns:
            - dict: For pre-signed single-step uploads (e.g., Bedrock S3)
            - str/bytes: For traditional file uploads
            - TwoStepFileUploadConfig: For two-step upload process (e.g., Manus, GCS)
        """

    @abstractmethod
    def transform_create_file_response(
        self,
        model: str | None,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: dict[str, object],
    ) -> OpenAIFileObject:
        pass

    @abstractmethod
    def transform_retrieve_file_request(
        self,
        file_id: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
    ) -> tuple[str, dict]:
        """Transform file retrieve request into provider-specific format."""

    @abstractmethod
    def transform_retrieve_file_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: dict[str, object],
    ) -> OpenAIFileObject:
        """Transform file retrieve response into OpenAI format."""

    def is_retrieve_file_response_successful(self, response: httpx.Response) -> bool:
        return not httpx.codes.is_error(response.status_code)

    @abstractmethod
    def transform_delete_file_request(
        self,
        file_id: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
    ) -> tuple[str, dict]:
        """Transform file delete request into provider-specific format."""

    @abstractmethod
    def transform_delete_file_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: dict[str, object],
    ) -> "FileDeleted":
        """Transform file delete response into OpenAI format."""

    @abstractmethod
    def transform_list_files_request(
        self,
        purpose: str | None,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
    ) -> tuple[str, dict]:
        """Transform file list request into provider-specific format."""

    def transform_list_files_next_request(
        self,
        raw_response: httpx.Response,
        optional_params: Mapping[str, object],
        litellm_params: dict,  # mutable-ok: carries provider stashes from the request transform to the response one
    ) -> tuple[str, dict[str, str]] | None:
        """Request for the page after `raw_response`, or None once the listing is complete."""
        return None

    @abstractmethod
    def transform_list_files_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: dict[str, object],
    ) -> list[OpenAIFileObject]:
        """Transform file list response into OpenAI format."""

    @abstractmethod
    def transform_file_content_request(
        self,
        file_content_request: "FileContentRequest",
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
    ) -> tuple[str, dict]:
        """Transform file content request into provider-specific format."""

    @abstractmethod
    def transform_file_content_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: dict[str, object],
    ) -> "HttpxBinaryResponseContent":
        """Transform file content response into OpenAI format."""

    async def transform_file_content_stream(
        self,
        *,
        stream_iterator: AsyncGenerator[bytes, None],
        headers: Mapping[str, str],
        request_url: str,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: dict[str, object],
    ) -> FileContentStreamingResult:
        """Transform a streamed file content body. Passes the upstream bytes and headers through by default."""
        return FileContentStreamingResult(stream_iterator=stream_iterator, headers=headers)

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        raise NotImplementedError(
            "AudioTranscriptionConfig does not need a request transformation for audio transcription models"
        )

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        raise NotImplementedError(
            "AudioTranscriptionConfig does not need a response transformation for audio transcription models"
        )


class BaseFileEndpoints(ABC):
    @abstractmethod
    async def acreate_file(
        self,
        create_file_request: CreateFileRequest,
        llm_router: Router,
        target_model_names_list: list[str],
        litellm_parent_otel_span: Span | None,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> OpenAIFileObject:
        pass

    @abstractmethod
    async def afile_retrieve(
        self,
        file_id: str,
        litellm_parent_otel_span: Span | None,
        llm_router: Router | None = None,
    ) -> OpenAIFileObject:
        pass

    @abstractmethod
    async def afile_list(
        self,
        purpose: str | None,
        litellm_parent_otel_span: Span | None,
        user_api_key_dict: UserAPIKeyAuth,
        limit: int | None = None,
        after: str | None = None,
        model_scope: FileListModelScope | None = None,
        before: str | None = None,
        **data: dict,
    ) -> FileListPage:
        pass

    @abstractmethod
    async def afile_delete(
        self,
        file_id: str,
        litellm_parent_otel_span: Span | None,
        llm_router: Router,
        **data: dict,
    ) -> FileDeleted:
        pass

    @abstractmethod
    async def afile_content(
        self,
        file_id: str,
        litellm_parent_otel_span: Span | None,
        llm_router: Router,
        **data: object,
    ) -> "HttpxBinaryResponseContent":
        pass
