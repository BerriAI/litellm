import os
import re
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Final, Literal, cast

from httpx import Headers, Response
from pydantic import TypeAdapter, ValidationError

from litellm.exceptions import ModelNotMappedError
from litellm.litellm_core_utils.aws_partition import is_bedrock_arn
from litellm.litellm_core_utils.cloud_storage_security import (
    BEDROCK_MANAGED_S3_BATCH_PREFIX,
)
from litellm.litellm_core_utils.core_helpers import SupportsGet, require_get
from litellm.litellm_core_utils.llm_request_utils import is_in_cost_map
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.llms.base_llm.batches.transformation import BaseBatchesConfig
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.bedrock.web_identity_session_policy import BEDROCK_BATCHES_SESSION_POLICY, WebIdentitySessionPolicy
from litellm.types.llms.bedrock import (
    BedrockCreateBatchRequest,
    BedrockInputDataConfig,
    BedrockOutputDataConfig,
    BedrockS3InputDataConfig,
    BedrockS3OutputDataConfig,
    BedrockTag,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    CreateBatchRequest,
)
from litellm.types.utils import LiteLLMBatch, LlmProviders, Usage

from ..base_aws_llm import BaseAWSLLM
from ..common_utils import (
    CommonBatchFilesUtils,
    bedrock_control_plane_base_url,
    get_cached_model_info,
    merge_bedrock_aws_request_params,
    resolve_s3_bucket_owner,
    resolve_s3_encryption_key_id,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

# Bedrock batch input files are uploaded as
# s3://bucket/litellm-bedrock-files-{model, ":" -> "-"}-{uuid4}.jsonl (see
# _batch_s3_object_name in litellm/llms/bedrock/files/transformation.py). A uuid4 is always 36 hex/dash
# characters, so it can be stripped off the end unambiguously even though the
# model name itself may contain dashes.
_S3_BATCH_FILE_UUID_SUFFIX_PATTERN: Final = re.compile(
    r"-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\.jsonl$"
)

_MODEL_NAMING_ARN_RESOURCE_TYPES: Final = frozenset({"foundation-model", "inference-profile"})

_BEDROCK_TAGS_ADAPTER: Final[TypeAdapter[list[BedrockTag]]] = TypeAdapter(list[BedrockTag])
_DECODED_JSON: Final = TypeAdapter(object)
_ARN_FIELDS: Final = TypeAdapter(Mapping[str, str])


def _build_s3_input_config(s3_uri: str, s3_bucket_owner: str | None) -> BedrockS3InputDataConfig:
    if s3_bucket_owner is None:
        return BedrockS3InputDataConfig(s3Uri=s3_uri)
    return BedrockS3InputDataConfig(s3Uri=s3_uri, s3BucketOwner=s3_bucket_owner)


def _build_s3_output_config(
    s3_uri: str, s3_bucket_owner: str | None, s3_encryption_key_id: str | None
) -> BedrockS3OutputDataConfig:
    if s3_bucket_owner is None:
        if s3_encryption_key_id is None:
            return BedrockS3OutputDataConfig(s3Uri=s3_uri)
        return BedrockS3OutputDataConfig(s3Uri=s3_uri, s3EncryptionKeyId=s3_encryption_key_id)
    if s3_encryption_key_id is None:
        return BedrockS3OutputDataConfig(s3Uri=s3_uri, s3BucketOwner=s3_bucket_owner)
    return BedrockS3OutputDataConfig(
        s3Uri=s3_uri, s3BucketOwner=s3_bucket_owner, s3EncryptionKeyId=s3_encryption_key_id
    )


def _validate_bedrock_tags(raw_tags: object) -> list[BedrockTag]:
    try:
        return _BEDROCK_TAGS_ADAPTER.validate_python(raw_tags, strict=True)
    except ValidationError as e:
        raise ValueError(
            "Invalid 'bedrock_tags' value. Expected a list of {'key': <str>, 'value': <str>} dicts, "
            f"e.g. [{{'key': 'team', 'value': 'genai'}}]. Got: {raw_tags!r}"
        ) from e


def openai_endpoint_for_bedrock_job_model(
    model_id: object,
) -> Literal["/v1/chat/completions", "/v1/embeddings"]:
    if not isinstance(model_id, str) or not model_id:
        return "/v1/chat/completions"
    try:
        model_info: Final = get_cached_model_info()(model=model_id, custom_llm_provider="bedrock")
    except ModelNotMappedError:
        return "/v1/chat/completions"
    is_embedding_model: Final = (
        model_info.get("mode") == "embedding" or model_info.get("output_vector_size") is not None
    )
    return "/v1/embeddings" if is_embedding_model else "/v1/chat/completions"


def _parsed_arn(value: object) -> Mapping[str, str] | None:
    from botocore.utils import ArnParser

    if not isinstance(value, str) or not ArnParser.is_arn(value):
        return None
    return _ARN_FIELDS.validate_python(ArnParser().parse_arn(value))


def _bedrock_cost_model_in_region(model_id: str, region: str | None) -> str:
    regional_model: Final = f"bedrock/{region}/{model_id}"
    return regional_model if region and is_in_cost_map(regional_model) else f"bedrock/{model_id}"


def bedrock_batch_job_cost_model(batch_metadata: Mapping[str, object] | None) -> str | None:
    if batch_metadata is None:
        return None
    job_model: Final = batch_metadata.get("model_arn") or batch_metadata.get("modelId")
    if not isinstance(job_model, str) or not job_model:
        return None
    if not job_model.startswith("arn:"):
        job_arn: Final = _parsed_arn(batch_metadata.get("job_arn"))
        return _bedrock_cost_model_in_region(job_model, None if job_arn is None else job_arn["region"])
    arn: Final = _parsed_arn(job_model)
    if arn is None:
        return None
    resource_type, _, model_id = arn["resource"].partition("/")
    if resource_type not in _MODEL_NAMING_ARN_RESOURCE_TYPES or not model_id:
        return None
    return _bedrock_cost_model_in_region(model_id, arn["region"])


def titan_embedding_usage_from_batch_output(model_output: Mapping[str, object]) -> Usage | None:
    """Titan embedding batch lines report usage as a top-level inputTextTokenCount, not a usage block."""
    if "embedding" not in model_output and "embeddingsByType" not in model_output:
        return None
    input_text_token_count: Final = model_output.get("inputTextTokenCount")
    if isinstance(input_text_token_count, bool) or not isinstance(input_text_token_count, int):
        return None
    return Usage(
        prompt_tokens=input_text_token_count,
        completion_tokens=0,
        total_tokens=input_text_token_count,
    )


class BedrockBatchesConfig(BaseAWSLLM, BaseBatchesConfig):
    """
    Config for Bedrock Batches - handles batch job creation and management for Bedrock
    """

    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = BEDROCK_BATCHES_SESSION_POLICY

    def __init__(self):
        super().__init__()
        self.common_utils = CommonBatchFilesUtils(self)

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.BEDROCK

    @classmethod
    def _get_bare_model_name_from_s3_key(cls, object_key: str) -> str | None:
        if not object_key.startswith(BEDROCK_MANAGED_S3_BATCH_PREFIX):
            return None
        model_part: Final = object_key[len(BEDROCK_MANAGED_S3_BATCH_PREFIX) :]
        match: Final = _S3_BATCH_FILE_UUID_SUFFIX_PATTERN.search(model_part)
        if not match or match.start() == 0:
            return None
        return model_part[: match.start()]

    @classmethod
    def is_unmanaged_s3_batch_input_file_id(cls, input_file_id: str | None) -> bool:
        """
        Returns True if `input_file_id` is a raw s3:// Bedrock batch input file (i.e. not a
        LiteLLM-managed unified file id) whose object key embeds the model name in the
        `litellm-bedrock-files-{model}-{uuid}.jsonl` layout.
        """
        if input_file_id is None or not input_file_id.startswith("s3://"):
            return False
        object_key: Final = input_file_id.rsplit("/", 1)[-1]
        return cls._get_bare_model_name_from_s3_key(object_key) is not None

    @classmethod
    def get_bare_model_name_from_s3_file(cls, input_file_id: str) -> str:
        """
        Extracts the bare model name (e.g. "us.anthropic.claude-sonnet-4-20250514-v1-0") from
        an unmanaged batch's s3:// input file id. Note any ":" in the original model id was
        replaced with "-" at upload time, so callers must fuzzy-match against configured
        deployments rather than expect an exact string match.
        """
        object_key: Final = input_file_id.rsplit("/", 1)[-1]
        bare_model_name: Final = cls._get_bare_model_name_from_s3_key(object_key)
        assert bare_model_name is not None  # narrowed by is_unmanaged_s3_batch_input_file_id
        return bare_model_name

    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        """
        Validate and prepare environment for Bedrock batch requests.
        AWS credentials are handled by BaseAWSLLM.
        """
        # Add any Bedrock-specific headers if needed
        return headers

    def get_complete_batch_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        data: CreateBatchRequest,
    ) -> str:
        """
        Get the complete URL for Bedrock batch creation.
        Bedrock batch jobs are created via the model invocation job API.
        """
        request_params: Final = merge_bedrock_aws_request_params(litellm_params, optional_params)
        aws_region_name: Final = self._get_aws_region_name(request_params, model)

        control_plane_base: Final = bedrock_control_plane_base_url(
            request_params.get("aws_bedrock_control_plane_endpoint"), aws_region_name
        )
        bedrock_endpoint: Final = f"{control_plane_base}/model-invocation-job"

        return bedrock_endpoint

    def transform_create_batch_request(
        self,
        model: str,
        create_batch_data: CreateBatchRequest,
        optional_params: dict,
        litellm_params: dict,
    ) -> dict[str, object]:
        """
        Transform the batch creation request to Bedrock format.

        Bedrock batch inference requires:
        - modelId: The Bedrock model ID
        - jobName: Unique name for the batch job
        - inputDataConfig: Configuration for input data (S3 location)
        - outputDataConfig: Configuration for output data (S3 location)
        - roleArn: IAM role ARN for the batch job
        """
        # Get required parameters
        input_file_id: Final = create_batch_data.get("input_file_id")
        if not input_file_id:
            raise ValueError("input_file_id is required for Bedrock batch creation")

        # Extract S3 information from file ID using common utility
        input_bucket, input_key = self.common_utils.parse_s3_uri(input_file_id)

        # Get output S3 configuration
        output_bucket = litellm_params.get("s3_output_bucket_name") or os.getenv("AWS_S3_OUTPUT_BUCKET_NAME")
        if not output_bucket:
            # Use same bucket as input if no output bucket specified
            output_bucket = input_bucket

        # Get IAM role ARN
        role_arn: Final = (
            litellm_params.get("aws_batch_role_arn")
            or optional_params.get("aws_batch_role_arn")
            or os.getenv("AWS_BATCH_ROLE_ARN")
        )
        if not role_arn:
            raise ValueError(
                "AWS IAM role ARN is required for Bedrock batch jobs. "
                "Set 'aws_batch_role_arn' in litellm_params or AWS_BATCH_ROLE_ARN env var"
            )

        if not model:
            raise ValueError("Could not determine Bedrock model ID. Please pass `model` in your request body.")

        # Generate job name with the correct model ID using common utility
        job_name: Final = self.common_utils.generate_unique_job_name(model, prefix="litellm")
        output_key: Final = f"litellm-batch-outputs/{job_name}/"

        s3_bucket_owner: Final = resolve_s3_bucket_owner(litellm_params=litellm_params, optional_params=optional_params)
        s3_encryption_key_id: Final = resolve_s3_encryption_key_id(
            litellm_params=litellm_params,
            optional_params=optional_params,
        )
        input_data_config: Final[BedrockInputDataConfig] = {
            "s3InputDataConfig": _build_s3_input_config(
                s3_uri=f"s3://{input_bucket}/{input_key}", s3_bucket_owner=s3_bucket_owner
            )
        }
        output_data_config: Final[BedrockOutputDataConfig] = {
            "s3OutputDataConfig": _build_s3_output_config(
                s3_uri=f"s3://{output_bucket}/{output_key}",
                s3_bucket_owner=s3_bucket_owner,
                s3_encryption_key_id=s3_encryption_key_id,
            )
        }

        # Create Bedrock batch request with proper typing
        bedrock_request: Final[BedrockCreateBatchRequest] = {
            "modelId": model,
            "jobName": job_name,
            "inputDataConfig": input_data_config,
            "outputDataConfig": output_data_config,
            "roleArn": role_arn,
        }

        config_bedrock_tags: Final = litellm_params.get("bedrock_tags")
        bedrock_tags = config_bedrock_tags if config_bedrock_tags is not None else optional_params.get("bedrock_tags")
        if bedrock_tags is not None:
            bedrock_request["tags"] = _validate_bedrock_tags(bedrock_tags)

        # Add optional parameters if provided
        completion_window: Final = create_batch_data.get("completion_window")
        if completion_window:
            # Map OpenAI completion window to Bedrock timeout
            # OpenAI uses "24h", Bedrock expects timeout in hours
            if completion_window == "24h":
                bedrock_request["timeoutDurationInHours"] = 24

        # For Bedrock, we need to return a pre-signed request with AWS auth headers
        # Use common utility for AWS signing
        request_params: Final = merge_bedrock_aws_request_params(litellm_params, optional_params)
        aws_region_name: Final = self._get_aws_region_name(request_params, model)
        control_plane_base: Final = bedrock_control_plane_base_url(
            request_params.get("aws_bedrock_control_plane_endpoint"), aws_region_name
        )
        endpoint_url: Final = f"{control_plane_base}/model-invocation-job"
        signed_headers, signed_data = self.common_utils.sign_aws_request(
            service_name="bedrock",
            data=bedrock_request,
            endpoint_url=endpoint_url,
            optional_params=request_params,
            method="POST",
        )

        # Return a pre-signed request format that the HTTP handler can use
        return {
            "method": "POST",
            "url": endpoint_url,
            "headers": signed_headers,
            "data": signed_data.decode("utf-8"),
        }

    def transform_create_batch_response(
        self,
        model: str | None,
        raw_response: Response,
        logging_obj: "LiteLLMLoggingObj",
        litellm_params: dict,
    ) -> LiteLLMBatch:
        """
        Transform Bedrock batch creation response to LiteLLM format.
        """
        try:
            decoded_response: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise ValueError(f"Failed to parse Bedrock batch response: {e}")

        response_data: Final = require_get(decoded_response)
        job_arn: Final = response_data.get("jobArn", "")
        status_str: Final[str] = str(response_data.get("status", "Submitted"))

        # Map Bedrock status to OpenAI-compatible status
        status_mapping: Final[dict[str, str]] = {
            "Submitted": "validating",
            "Validating": "validating",
            "Scheduled": "in_progress",
            "InProgress": "in_progress",
            "PartiallyCompleted": "completed",
            "Completed": "completed",
            "Failed": "failed",
            "Stopping": "cancelling",
            "Stopped": "cancelled",
            "Expired": "expired",
        }

        openai_status: Final = cast(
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
            status_mapping.get(status_str, "validating"),
        )

        # Get original request data from litellm_params if available
        original_request: Final = litellm_params.get("original_batch_request", {})

        # Create LiteLLM batch object
        return LiteLLMBatch.model_validate(
            {
                "id": job_arn,  # Use ARN as the batch ID
                "object": "batch",
                "endpoint": original_request.get("endpoint", "/v1/chat/completions"),
                "errors": None,
                "input_file_id": original_request.get("input_file_id", ""),
                "completion_window": original_request.get("completion_window", "24h"),
                "status": openai_status,
                "output_file_id": None,  # Will be populated when job completes
                "error_file_id": None,
                "created_at": int(time.time()),
                "in_progress_at": int(time.time()) if status_str == "InProgress" else None,
                "expires_at": None,
                "finalizing_at": None,
                "completed_at": None,
                "failed_at": None,
                "expired_at": None,
                "cancelling_at": None,
                "cancelled_at": None,
                "request_counts": None,
                "metadata": self._get_openai_compatible_batch_metadata(original_request.get("metadata", {})),
            }
        )

    @staticmethod
    def _get_openai_compatible_batch_metadata(metadata: object) -> dict[str, str]:
        """
        OpenAI Batch metadata only accepts string values.
        """
        if not isinstance(metadata, dict):
            return {}

        sanitized_metadata: Final[dict[str, str]] = {}
        for key, value in metadata.items():
            if key == "standard_logging_guardrail_information" or value is None:
                continue

            str_key = str(key)
            if isinstance(value, str):
                sanitized_metadata[str_key] = value
            else:
                sanitized_metadata[str_key] = safe_dumps(value)

        return sanitized_metadata

    def transform_retrieve_batch_request(
        self,
        batch_id: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> dict[str, object]:
        """
        Transform batch retrieval request for Bedrock.

        Args:
            batch_id: Bedrock job ARN
            optional_params: Optional parameters
            litellm_params: LiteLLM parameters

        Returns:
            Transformed request data for Bedrock GetModelInvocationJob API
        """
        # For Bedrock, batch_id should be the full job ARN
        # The GetModelInvocationJob API expects the full ARN as the identifier
        if not is_bedrock_arn(batch_id):
            raise ValueError(f"Invalid batch_id format. Expected ARN, got: {batch_id}")

        # Extract the job identifier from the ARN - use the full ARN path part
        # ARN format: arn:aws:bedrock:region:account:model-invocation-job/job-name
        arn_parts: Final = batch_id.split(":")
        if len(arn_parts) < 6:
            raise ValueError(f"Invalid ARN format: {batch_id}")

        region: Final = arn_parts[3]
        if not re.match(r"^[a-z][a-z0-9-]*$", region):
            raise ValueError(f"Invalid region in ARN: {batch_id}")

        # Build the endpoint URL for GetModelInvocationJob
        # AWS API format: GET /model-invocation-job/{jobIdentifier}
        # Use the FULL ARN as jobIdentifier and URL-encode it (includes ':' and '/')
        import urllib.parse as _ul

        encoded_arn: Final = _ul.quote(batch_id, safe="")
        request_params: Final = merge_bedrock_aws_request_params(litellm_params, optional_params)
        control_plane_base: Final = bedrock_control_plane_base_url(
            request_params.get("aws_bedrock_control_plane_endpoint"), region
        )
        endpoint_url: Final = f"{control_plane_base}/model-invocation-job/{encoded_arn}"

        # Use common utility for AWS signing
        signed_headers, _ = self.common_utils.sign_aws_request(
            service_name="bedrock",
            data={},  # GET request has no body
            endpoint_url=endpoint_url,
            optional_params=request_params,
            method="GET",
        )

        # Return pre-signed request format
        return {
            "method": "GET",
            "url": endpoint_url,
            "headers": signed_headers,
            "data": None,
        }

    def _parse_timestamps_and_status(
        self, response_data: SupportsGet, status_str: str
    ) -> tuple[int | None, int | None, int | None, int | None, int | None, int | None]:
        """Helper to parse timestamps based on status."""
        import datetime

        def parse_timestamp(ts_str: str | None) -> int | None:
            if not ts_str:
                return None
            try:
                dt: Final = datetime.datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                return int(dt.timestamp())
            except Exception:
                return None

        created_at: Final = parse_timestamp(
            str(response_data.get("submitTime")) if response_data.get("submitTime") is not None else None
        )
        in_progress_states: Final = {"InProgress", "Validating", "Scheduled"}
        in_progress_at: Final = (
            parse_timestamp(
                str(response_data.get("lastModifiedTime"))
                if response_data.get("lastModifiedTime") is not None
                else None
            )
            if status_str in in_progress_states
            else None
        )
        completed_at: Final = (
            parse_timestamp(str(response_data.get("endTime")) if response_data.get("endTime") is not None else None)
            if status_str in {"Completed", "PartiallyCompleted"}
            else None
        )
        failed_at: Final = (
            parse_timestamp(str(response_data.get("endTime")) if response_data.get("endTime") is not None else None)
            if status_str == "Failed"
            else None
        )
        cancelled_at: Final = (
            parse_timestamp(str(response_data.get("endTime")) if response_data.get("endTime") is not None else None)
            if status_str == "Stopped"
            else None
        )
        expires_at: Final = parse_timestamp(
            str(response_data.get("jobExpirationTime")) if response_data.get("jobExpirationTime") is not None else None
        )

        return (
            created_at,
            in_progress_at,
            completed_at,
            failed_at,
            cancelled_at,
            expires_at,
        )

    def parse_timestamps_and_status(
        self,
        response_data: Mapping[str, object],
        status_str: str,
    ) -> tuple[int | None, int | None, int | None, int | None, int | None, int | None]:
        return self._parse_timestamps_and_status(response_data, status_str)

    def _extract_file_configs(self, response_data: SupportsGet) -> tuple[object, object]:
        """Helper to extract input and output file configurations."""
        # Extract input file ID
        input_file_id = ""
        input_data_config: Final = response_data.get("inputDataConfig", {})
        if isinstance(input_data_config, dict):
            s3_input_config: Final = input_data_config.get("s3InputDataConfig", {})
            if isinstance(s3_input_config, dict):
                input_file_id = s3_input_config.get("s3Uri", "")

        # Extract output file ID
        output_file_id = None
        output_data_config: Final = response_data.get("outputDataConfig", {})
        if isinstance(output_data_config, dict):
            s3_output_config: Final = output_data_config.get("s3OutputDataConfig", {})
            if isinstance(s3_output_config, dict):
                output_file_id = s3_output_config.get("s3Uri", "")

        return input_file_id, output_file_id

    def _extract_errors_and_metadata(self, response_data, raw_response: Response):
        """Helper to extract errors and enriched metadata."""
        # Extract errors
        message: Final = response_data.get("message")
        errors = None
        if message:
            from openai.types.batch import Errors
            from openai.types.batch_error import BatchError

            errors = Errors(
                data=[BatchError(message=message, code=str(raw_response.status_code))],
                object="list",
            )

        # Enrich metadata with useful Bedrock fields
        enriched_metadata_raw: Final[dict[str, object]] = {
            "jobName": response_data.get("jobName"),
            "clientRequestToken": response_data.get("clientRequestToken"),
            "modelId": response_data.get("modelId"),
            "roleArn": response_data.get("roleArn"),
            "timeoutDurationInHours": response_data.get("timeoutDurationInHours"),
            "vpcConfig": response_data.get("vpcConfig"),
        }
        import json as _json

        enriched_metadata: Final[dict[str, str]] = {}
        for _k, _v in enriched_metadata_raw.items():
            if _v is None:
                continue
            if isinstance(_v, (dict, list)):
                try:
                    enriched_metadata[_k] = _json.dumps(_v)
                except Exception:
                    enriched_metadata[_k] = str(_v)
            else:
                enriched_metadata[_k] = str(_v)

        return errors, enriched_metadata

    def transform_retrieve_batch_response(
        self,
        model: str | None,
        raw_response: Response,
        logging_obj: "LiteLLMLoggingObj",
        litellm_params: Mapping[str, object],
    ) -> LiteLLMBatch:
        """
        Transform Bedrock batch retrieval response to LiteLLM format.
        """
        try:
            decoded_response: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise ValueError(f"Failed to parse Bedrock batch response: {e}")

        response_data: Final = require_get(decoded_response)

        job_arn: Final = response_data.get("jobArn", "")
        status_str: Final[str] = str(response_data.get("status", "Submitted"))

        # Map Bedrock status to OpenAI-compatible status
        status_mapping: Final[dict[str, str]] = {
            "Submitted": "validating",
            "Validating": "validating",
            "Scheduled": "in_progress",
            "InProgress": "in_progress",
            "PartiallyCompleted": "completed",
            "Completed": "completed",
            "Failed": "failed",
            "Stopping": "cancelling",
            "Stopped": "cancelled",
            "Expired": "expired",
        }
        openai_status: Final = cast(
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
            status_mapping.get(status_str, "validating"),
        )

        # Parse timestamps
        (
            created_at,
            in_progress_at,
            completed_at,
            failed_at,
            cancelled_at,
            expires_at,
        ) = self._parse_timestamps_and_status(response_data, status_str)

        # Extract file configurations
        input_file_id, output_file_id = self._extract_file_configs(response_data)

        # Extract errors and metadata
        errors, enriched_metadata = self._extract_errors_and_metadata(response_data, raw_response)

        return LiteLLMBatch.model_validate(
            {
                "id": job_arn,
                "object": "batch",
                "endpoint": openai_endpoint_for_bedrock_job_model(response_data.get("modelId")),
                "errors": errors,
                "input_file_id": input_file_id,
                "completion_window": "24h",
                "status": openai_status,
                "output_file_id": output_file_id,
                "error_file_id": None,
                "created_at": created_at or int(time.time()),
                "in_progress_at": in_progress_at,
                "expires_at": expires_at,
                "finalizing_at": None,
                "completed_at": completed_at,
                "failed_at": failed_at,
                "expired_at": None,
                "cancelling_at": None,
                "cancelled_at": cancelled_at,
                "request_counts": None,
                "metadata": enriched_metadata,
            }
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, str] | Headers
    ) -> BaseLLMException:
        """
        Get Bedrock-specific error class using common utility.
        """
        return self.common_utils.get_error_class(error_message, status_code, headers)
