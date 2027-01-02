"""
Anthropic Files API transformation config.

Implements BaseFilesConfig for Anthropic's Files API (beta).
Reference: https://docs.anthropic.com/en/docs/build-with-claude/files

Anthropic Files API endpoints:
- POST   /v1/files              - Upload a file
- GET    /v1/files              - List files
- GET    /v1/files/{file_id}    - Retrieve file metadata
- DELETE /v1/files/{file_id}    - Delete a file
- GET    /v1/files/{file_id}/content - Download file content
"""

import calendar
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, cast

import httpx2 as httpx
from openai.types.file_deleted import FileDeleted
from pydantic import ConfigDict, TypeAdapter

from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
    extract_file_data,
)
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.files.transformation import (
    BaseFilesConfig,
    LiteLLMLoggingObj,
)
from litellm.types.llms.openai import (
    CreateFileRequest,
    FileContentRequest,
    HttpxBinaryResponseContent,
    OpenAICreateFileRequestOptionalParams,
    OpenAIFileObject,
)
from litellm.types.utils import LlmProviders

from ..common_utils import (
    AnthropicError,
    AnthropicModelInfo,
    merge_anthropic_beta_headers,
    without_caller_credential_headers,
)

if TYPE_CHECKING:
    from litellm.types.llms.openai import AllMessageValues


ANTHROPIC_FILES_API_BASE: Final = "https://api.anthropic.com"
ANTHROPIC_FILES_BETA_HEADER: Final = "files-api-2025-04-14"
ANTHROPIC_MESSAGE_BATCH_ID_PREFIX: Final = "msgbatch_"

_JSON_OBJECT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_ITEMS: Final = TypeAdapter(Iterable[object], config=ConfigDict(hide_input_in_errors=True))


class AnthropicFilesConfig(BaseFilesConfig):
    """
    Transformation config for Anthropic Files API.

    Anthropic uses:
    - x-api-key header for authentication
    - anthropic-beta: files-api-2025-04-14 header
    - multipart/form-data for file uploads
    - purpose="messages" (Anthropic-specific, not for batches/fine-tuning)
    """

    def __init__(self):
        pass

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.ANTHROPIC

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        api_base = AnthropicModelInfo.get_api_base(api_base) or ANTHROPIC_FILES_API_BASE
        return join_api_base(api_base, "v1/files")

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,
    ) -> BaseLLMException:
        return AnthropicError(
            status_code=status_code,
            message=error_message,
            headers=(cast(httpx.Headers, headers) if isinstance(headers, dict) else headers),
        )

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: Sequence[object],
        optional_params: Mapping[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        params_mapping, resolved_api_base = self._resolve_params(litellm_params, api_base)
        auth_header: Final = AnthropicModelInfo.get_auth_header(
            api_key, resolved_api_base, litellm_params=params_mapping, allow_workload_identity=True
        )
        return self._finalize_headers(headers, auth_header)

    async def avalidate_environment(
        self,
        headers: dict,  # mutable-ok: mirrors the sync validate_environment contract this overrides
        model: str,
        messages: "list[AllMessageValues]",  # mutable-ok: mirrors the sync validate_environment contract this overrides
        optional_params: dict[str, object],  # mutable-ok: mirrors the sync validate_environment contract this overrides
        litellm_params: dict[str, object],  # mutable-ok: mirrors the sync validate_environment contract this overrides
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: mirrors the sync validate_environment contract this overrides
        """Async counterpart of validate_environment: the WIF tier can block on a token
        exchange POST, so async callers await it off the event loop."""
        params_mapping, resolved_api_base = self._resolve_params(litellm_params, api_base)
        auth_header: Final = await AnthropicModelInfo.aget_auth_header(
            api_key, resolved_api_base, litellm_params=params_mapping, allow_workload_identity=True
        )
        return self._finalize_headers(headers, auth_header)

    @staticmethod
    def _resolve_params(litellm_params: dict, api_base: str | None) -> tuple[Mapping[str, object] | None, str | None]:
        params_mapping: Final = litellm_params if isinstance(litellm_params, dict) else None
        resolved_api_base: Final = (
            api_base if api_base is not None or params_mapping is None else params_mapping.get("api_base")
        )
        return params_mapping, resolved_api_base

    @staticmethod
    def _finalize_headers(headers: dict, auth_header: Mapping[str, str] | None) -> dict:  # mutable-ok: out-param
        if auth_header is None:
            raise ValueError(
                "Anthropic API key is required. Set ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN environment variable or pass api_key parameter."
            )
        merged_beta: Final = merge_anthropic_beta_headers(
            merge_anthropic_beta_headers(headers.get("anthropic-beta"), auth_header.get("anthropic-beta")),
            ANTHROPIC_FILES_BETA_HEADER,
        )
        return {
            **without_caller_credential_headers(headers),
            **auth_header,
            "anthropic-version": "2023-06-01",
            "anthropic-beta": merged_beta,
        }

    def get_supported_openai_params(self, model: str) -> list[OpenAICreateFileRequestOptionalParams]:
        return ["purpose"]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        return optional_params

    def transform_create_file_request(
        self,
        model: str,
        create_file_data: CreateFileRequest,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> dict[str, object]:
        """
        Transform to multipart form data for Anthropic file upload.

        Anthropic expects: POST /v1/files with multipart form-data
        - file: the file content
        - purpose: "messages" (defaults to "messages" if not provided)
        """
        file_data: Final = create_file_data.get("file")
        if file_data is None:
            raise ValueError("File data is required")

        extracted: Final = extract_file_data(file_data)
        filename: Final = extracted["filename"] or f"file_{int(time.time())}"
        content: Final = extracted["content"]
        content_type: Final = extracted.get("content_type", "application/octet-stream")

        purpose: Final = create_file_data.get("purpose", "messages")

        return {
            "file": (filename, content, content_type),
            "purpose": (None, purpose),
        }

    def transform_create_file_response(
        self,
        model: str | None,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> OpenAIFileObject:
        """
        Transform Anthropic file response to OpenAI format.

        Anthropic response:
        {
            "id": "file-xxx",
            "type": "file",
            "filename": "document.pdf",
            "mime_type": "application/pdf",
            "size_bytes": 12345,
            "created_at": "2025-01-01T00:00:00Z"
        }
        """
        response_json: Final = _JSON_OBJECT.validate_python(raw_response.json())
        return self._parse_anthropic_file(response_json)

    def transform_retrieve_file_request(
        self,
        file_id: str,
        optional_params: Mapping[str, object],
        litellm_params: dict,
    ) -> tuple[str, dict[str, str]]:
        api_base: Final = AnthropicModelInfo.get_api_base(litellm_params.get("api_base")) or ANTHROPIC_FILES_API_BASE
        encoded_file_id: Final = encode_url_path_segment(file_id, field_name="file_id")
        return join_api_base(api_base, f"v1/files/{encoded_file_id}"), {}

    def transform_retrieve_file_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> OpenAIFileObject:
        response_json: Final = _JSON_OBJECT.validate_python(raw_response.json())
        return self._parse_anthropic_file(response_json)

    def transform_delete_file_request(
        self,
        file_id: str,
        optional_params: Mapping[str, object],
        litellm_params: dict,
    ) -> tuple[str, dict[str, str]]:
        api_base: Final = AnthropicModelInfo.get_api_base(litellm_params.get("api_base")) or ANTHROPIC_FILES_API_BASE
        encoded_file_id: Final = encode_url_path_segment(file_id, field_name="file_id")
        return join_api_base(api_base, f"v1/files/{encoded_file_id}"), {}

    def transform_delete_file_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> FileDeleted:
        response_json: Final = _JSON_OBJECT.validate_python(raw_response.json())
        file_id: Final = response_json.get("id", "")
        return FileDeleted.model_validate({"id": file_id, "deleted": True, "object": "file"})

    def transform_list_files_request(
        self,
        purpose: str | None,
        optional_params: Mapping[str, object],
        litellm_params: dict,
    ) -> tuple[str, dict[str, str]]:
        api_base: Final = AnthropicModelInfo.get_api_base(litellm_params.get("api_base")) or ANTHROPIC_FILES_API_BASE
        url: Final = join_api_base(api_base, "v1/files")
        params: Final[dict[str, str]] = {}
        if purpose:
            params["purpose"] = purpose
        return url, params

    def transform_list_files_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> list[OpenAIFileObject]:
        """
        Anthropic list response:
        {
            "data": [...],
            "has_more": false,
            "first_id": "...",
            "last_id": "..."
        }
        """
        response_json: Final = _JSON_OBJECT.validate_python(raw_response.json())
        files_data: Final = _JSON_ITEMS.validate_python(response_json.get("data", []))
        return [self._parse_anthropic_file(_JSON_OBJECT.validate_python(f)) for f in files_data]

    def transform_file_content_request(
        self,
        file_content_request: FileContentRequest,
        optional_params: Mapping[str, object],
        litellm_params: dict,
    ) -> tuple[str, dict[str, str]]:
        file_id: Final = file_content_request.get("file_id")
        api_base: Final = AnthropicModelInfo.get_api_base(litellm_params.get("api_base")) or ANTHROPIC_FILES_API_BASE
        encoded_file_id: Final = encode_url_path_segment(file_id, field_name="file_id")
        if file_id.startswith(ANTHROPIC_MESSAGE_BATCH_ID_PREFIX):
            return join_api_base(api_base, f"v1/messages/batches/{encoded_file_id}/results"), {}
        return join_api_base(api_base, f"v1/files/{encoded_file_id}/content"), {}

    def transform_file_content_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> HttpxBinaryResponseContent:
        return HttpxBinaryResponseContent(response=raw_response)

    @staticmethod
    def _parse_anthropic_file(file_data: dict) -> OpenAIFileObject:
        """Parse Anthropic file object into OpenAI format."""
        created_at_str: Final = file_data.get("created_at", "")
        if created_at_str:
            try:
                created_at = int(
                    calendar.timegm(
                        time.strptime(
                            created_at_str.replace("Z", "+00:00")[:19],
                            "%Y-%m-%dT%H:%M:%S",
                        )
                    )
                )
            except (ValueError, TypeError):
                created_at = int(time.time())
        else:
            created_at = int(time.time())

        return OpenAIFileObject(
            id=file_data.get("id", ""),
            bytes=file_data.get("size_bytes", file_data.get("bytes", 0)),
            created_at=created_at,
            filename=file_data.get("filename", ""),
            object="file",
            purpose=file_data.get("purpose", "messages"),
            status="uploaded",
            status_details=None,
        )
