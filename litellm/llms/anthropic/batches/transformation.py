import json
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import httpx2 as httpx
from httpx2 import Headers, Response
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm.litellm_core_utils.core_helpers import subscript
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, ensure_api_route, join_api_base
from litellm.llms.base_llm.batches.transformation import BaseBatchesConfig
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.openai import AllMessageValues, CreateBatchRequest
from litellm.types.utils import LiteLLMBatch, LlmProviders, ModelResponse

from ..common_utils import merge_anthropic_beta_headers, without_caller_credential_headers

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LoggingClass = LiteLLMLoggingObj
else:
    LoggingClass = Any

_DECODED_JSON: Final = TypeAdapter(object)


class AnthropicBatchRequestCounts(TypedDict, total=False):
    """The ``request_counts`` object of an Anthropic Message Batch."""

    processing: ReadOnly[int]
    succeeded: ReadOnly[int]
    errored: ReadOnly[int]
    canceled: ReadOnly[int]
    expired: ReadOnly[int]


class AnthropicMessageBatch(TypedDict, total=False):
    """The fields of an Anthropic Message Batch that map onto an OpenAI Batch."""

    id: ReadOnly[str]
    processing_status: ReadOnly[str]
    created_at: ReadOnly[str | None]
    ended_at: ReadOnly[str | None]
    expires_at: ReadOnly[str | None]
    cancel_initiated_at: ReadOnly[str | None]
    archived_at: ReadOnly[str | None]
    request_counts: ReadOnly[AnthropicBatchRequestCounts]


class AnthropicBatchesConfig(BaseBatchesConfig):
    def __init__(self):
        from ..chat.transformation import AnthropicConfig
        from ..common_utils import AnthropicModelInfo

        self.anthropic_chat_config = AnthropicConfig()  # initialize once
        self.anthropic_model_info = AnthropicModelInfo()

    @property
    def custom_llm_provider(self) -> LlmProviders:
        """Return the LLM provider type for this configuration."""
        return LlmProviders.ANTHROPIC

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        """Validate and prepare environment-specific headers and parameters."""
        params_mapping: Final = litellm_params if isinstance(litellm_params, dict) else None
        if api_base is None and params_mapping is not None:
            api_base = params_mapping.get("api_base")
        auth_header: Final = self.anthropic_model_info.get_auth_header(
            api_key, api_base, litellm_params=params_mapping, allow_workload_identity=True
        )
        if auth_header is None:
            raise ValueError(
                "Missing Anthropic API Key - A call is being made to anthropic but no key is set either in the environment variables or via params"
            )
        merged_beta: Final = merge_anthropic_beta_headers(
            merge_anthropic_beta_headers(headers.get("anthropic-beta"), auth_header.get("anthropic-beta")),
            "message-batches-2024-09-24",
        )
        # The deployment's own credential is applied below, so a caller-supplied one must not
        # ride along: without this a minted federation Bearer travels beside the caller's x-api-key.
        return {
            **without_caller_credential_headers(headers),
            "accept": "application/json",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            **auth_header,
            "anthropic-beta": merged_beta,
        }

    def get_complete_batch_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        data: CreateBatchRequest,
    ) -> str:
        """Get the complete URL for batch creation request."""
        api_base = self.anthropic_model_info.resolve_anthropic_api_base(api_base)
        return ensure_api_route(api_base, "v1/messages/batches")

    def transform_create_batch_request(
        self,
        model: str,
        create_batch_data: CreateBatchRequest,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> bytes | str | dict[str, object]:
        """
        Transform the batch creation request to Anthropic format.

        Not currently implemented - placeholder to satisfy abstract base class.
        """
        raise NotImplementedError("Batch creation not yet implemented for Anthropic")

    def transform_create_batch_response(
        self,
        model: str | None,
        raw_response: httpx.Response,
        logging_obj: LoggingClass,
        litellm_params: Mapping[str, object],
    ) -> LiteLLMBatch:
        """
        Transform Anthropic MessageBatch creation response to LiteLLM format.

        Not currently implemented - placeholder to satisfy abstract base class.
        """
        raise NotImplementedError("Batch creation not yet implemented for Anthropic")

    def get_retrieve_batch_url(
        self,
        api_base: str | None,
        batch_id: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> str:
        """
        Get the complete URL for batch retrieval request.

        Args:
            api_base: Base API URL (optional, will use default if not provided)
            batch_id: Batch ID to retrieve
            optional_params: Optional parameters
            litellm_params: LiteLLM parameters

        Returns:
            Complete URL for Anthropic batch retrieval: {api_base}/v1/messages/batches/{batch_id}
        """
        api_base = self.anthropic_model_info.resolve_anthropic_api_base(api_base)
        encoded_batch_id: Final = encode_url_path_segment(batch_id, field_name="batch_id")
        return join_api_base(api_base, f"v1/messages/batches/{encoded_batch_id}")

    def transform_retrieve_batch_request(
        self,
        batch_id: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> bytes | str | dict[str, object]:
        """
        Transform batch retrieval request for Anthropic.

        For Anthropic, the URL is constructed by get_retrieve_batch_url(),
        so this method returns an empty dict (no additional request params needed).
        """
        # No additional request params needed - URL is handled by get_retrieve_batch_url
        return {}

    def transform_retrieve_batch_response(
        self,
        model: str | None,
        raw_response: httpx.Response,
        logging_obj: LoggingClass,
        litellm_params: Mapping[str, object],
    ) -> LiteLLMBatch:
        """Transform Anthropic MessageBatch retrieval response to LiteLLM format."""
        try:
            response_data: Final[AnthropicMessageBatch] = raw_response.json()
        except Exception as e:
            raise ValueError(f"Failed to parse Anthropic batch response: {e}")

        # Map Anthropic MessageBatch to OpenAI Batch format
        batch_id: Final = response_data.get("id", "")
        processing_status: Final = response_data.get("processing_status", "in_progress")

        # Map Anthropic processing_status to OpenAI status
        status_mapping: Final[
            Mapping[
                str,
                Literal[
                    "validating",
                    "failed",
                    "in_progress",
                    "finalizing",
                    "completed",
                    "expired",
                    "cancelling",
                    "cancelled",
                ],
            ]
        ] = {
            "in_progress": "in_progress",
            "canceling": "cancelling",
            "ended": "completed",
        }
        openai_status: Final = status_mapping.get(processing_status, "in_progress")

        # Parse timestamps
        def parse_timestamp(ts_str: str | None) -> int | None:
            if not ts_str:
                return None
            try:
                from datetime import datetime

                dt: Final = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                return int(dt.timestamp())
            except Exception:
                return None

        created_at: Final = parse_timestamp(response_data.get("created_at"))
        ended_at: Final = parse_timestamp(response_data.get("ended_at"))
        expires_at: Final = parse_timestamp(response_data.get("expires_at"))
        cancel_initiated_at: Final = parse_timestamp(response_data.get("cancel_initiated_at"))
        archived_at: Final = parse_timestamp(response_data.get("archived_at"))

        # Extract request counts
        request_counts_data: Final = response_data.get("request_counts", {})
        from openai.types.batch import BatchRequestCounts

        request_counts: Final = BatchRequestCounts(
            total=sum(
                [
                    request_counts_data.get("processing", 0),
                    request_counts_data.get("succeeded", 0),
                    request_counts_data.get("errored", 0),
                    request_counts_data.get("canceled", 0),
                    request_counts_data.get("expired", 0),
                ]
            ),
            completed=request_counts_data.get("succeeded", 0),
            failed=request_counts_data.get("errored", 0),
        )

        return LiteLLMBatch(
            id=batch_id,
            object="batch",
            endpoint="/v1/messages",
            errors=None,
            input_file_id="None",
            completion_window="24h",
            status=openai_status,
            output_file_id=batch_id,
            error_file_id=None,
            created_at=created_at or int(time.time()),
            in_progress_at=created_at if processing_status == "in_progress" else None,
            expires_at=expires_at,
            finalizing_at=None,
            completed_at=ended_at if processing_status == "ended" else None,
            failed_at=None,
            expired_at=archived_at if archived_at else None,
            cancelling_at=(cancel_initiated_at if processing_status == "canceling" else None),
            cancelled_at=(ended_at if processing_status == "canceling" and ended_at else None),
            request_counts=request_counts,
            metadata={},
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, str] | Headers
    ) -> "BaseLLMException":
        """Get the appropriate error class for Anthropic."""
        from ..common_utils import AnthropicError

        # Convert Dict to Headers if needed
        if isinstance(headers, dict):
            headers_obj: Headers | None = Headers(headers)
        else:
            headers_obj = headers if isinstance(headers, Headers) else None

        return AnthropicError(status_code=status_code, message=error_message, headers=headers_obj)

    def transform_response(
        self,
        model: str,
        raw_response: Response,
        model_response: ModelResponse,
        logging_obj: LoggingClass,
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        from litellm.cost.realtime.calculator import BaseTokenUsageProcessor
        from litellm.types.utils import Usage

        from ..chat.transformation import response_body

        response_text: Final = raw_response.text.strip()
        all_usage: Final[list[Usage]] = []

        try:
            # Split by newlines and try to parse each line as JSON
            lines: Final = response_text.split("\n")
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    response_json = _DECODED_JSON.validate_python(json.loads(line))
                    # Update model_response with the parsed JSON
                    completion_response = subscript(subscript(response_json, "result"), "message")
                    transformed_response = self.anthropic_chat_config.transform_parsed_response(
                        completion_response=response_body(completion_response),
                        raw_response=raw_response,
                        model_response=model_response,
                    )

                    transformed_response_usage = getattr(transformed_response, "usage", None)
                    if transformed_response_usage:
                        all_usage.append(cast(Usage, transformed_response_usage))
                except json.JSONDecodeError:
                    continue

            ## SUM ALL USAGE
            combined_usage: Final = BaseTokenUsageProcessor.combine_usage_objects(all_usage)
            setattr(model_response, "usage", combined_usage)

            return model_response
        except Exception as e:
            raise e
