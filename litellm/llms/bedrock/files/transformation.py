import base64
import json
import os
import posixpath
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from email.utils import parsedate_to_datetime
from itertools import chain
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal, Protocol, TypeAlias, TypedDict
from urllib.parse import quote, unquote, urlencode

import httpx
from httpx import Headers, Response
from openai.types.file_deleted import FileDeleted
from pydantic import ConfigDict, Field, TypeAdapter
from typing_extensions import ReadOnly
from typing_extensions import TypedDict as ExtraItemsTypedDict

from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.constants import BEDROCK_INVOKE_PROVIDERS_LITERAL
from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.files.utils import FilesAPIUtils
from litellm.litellm_core_utils.aws_partition import get_aws_dns_suffix
from litellm.litellm_core_utils.cloud_storage_security import (
    BEDROCK_MANAGED_S3_BATCH_PREFIX,
    BEDROCK_MANAGED_S3_OUTPUT_PREFIX,
    BEDROCK_MANAGED_S3_PREFIXES,
    BEDROCK_MANAGED_S3_UPLOAD_PREFIX,
    STORED_S3_BUCKET_PARAM,
    build_managed_cloud_object_name,
    encode_s3_object_key_for_url,
    s3_media_uris,
    sanitize_cloud_object_component,
    should_allow_legacy_cloud_file_ids,
    split_configured_cloud_bucket_name,
    validate_managed_cloud_file_id,
)
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, require_attributes
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    text_completion_prompt_to_messages,
)
from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
    extract_file_data,
)
from litellm.litellm_core_utils.tool_fields import hosted_mcp_batch_row_remedy, tool_params_without_hosted_mcp
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.base_llm.base_utils import map_developer_role_to_system_role
from litellm.llms.base_llm.chat.transformation import REQUEST_PARAMS, BaseLLMException
from litellm.llms.base_llm.files.batch_records import (
    responses_batch_body_to_chat_body,
    row_or_deployment_drop_params,
)
from litellm.llms.base_llm.files.transformation import (
    BaseFilesConfig,
    LiteLLMLoggingObj,
)
from litellm.llms.bedrock.common_utils import bedrock_service_tier_name
from litellm.llms.bedrock.web_identity_session_policy import BEDROCK_FILES_SESSION_POLICY, WebIdentitySessionPolicy
from litellm.llms.custom_httpx.sse_lines import split_sse_lines
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.bedrock import AwsAuthParams, BedrockBatchRecordKind
from litellm.types.llms.openai import (
    AllMessageValues,
    BatchInputFormat,
    CreateFileRequest,
    FileContentRequest,
    FileTypes,
    HttpxBinaryResponseContent,
    OpenAICreateFileRequestOptionalParams,
    OpenAIFileObject,
    PathLike,
)
from litellm.types.utils import ExtractedFileData, LlmProviders, SpecialEnums, is_litellm_owned_kwarg
from litellm.utils import get_llm_provider, get_optional_params

from ..application_inference_profile import model_behind_profile, profile_lookup_params
from ..base_aws_llm import BaseAWSLLM
from ..common_utils import (
    BedrockError,
    bedrock_batch_record_takes_native_output,
    bedrock_batch_structured_output_model,
    deployment_model_info,
    is_bedrock_application_inference_profile_arn,
    merge_bedrock_aws_request_params,
    resolve_s3_encryption_key_id,
)

S3_SIGNED_REQUEST_HEADERS_PARAM: Final = "_s3_signed_request_headers"
S3_RETRIEVE_FILE_ID_PARAM: Final = "_s3_retrieve_file_id"
S3_RETRIEVE_FILE_KEY_PARAM: Final = "_s3_retrieve_file_key"
S3_RETRIEVE_FILE_RELATIVE_KEY_PARAM: Final = "_s3_retrieve_file_relative_key"
_S3_SIGNED_REQUEST_HEADERS_ADAPTER: Final = TypeAdapter(
    Mapping[str, str],
    config=ConfigDict(strict=True),
)

LIST_FILES_PURPOSE_PARAM: Final = "_s3_list_files_purpose"

LIST_FILES_LOCATION_PARAM: Final = "_s3_list_files_location"
PROFILE_LINE_KEEPS_OPENAI_SHAPE_WARNING: Final = (
    "Bedrock batch input file line %s for application inference profile %s keeps the OpenAI record shape, since LiteLLM "
    "could not convert it for the model behind the profile (%s)"
)
PROFILE_RECORD_SHAPE_UNKNOWN_WARNING: Final = (
    "Bedrock batch file for application inference profile %s keeps the OpenAI record shape, since LiteLLM could not "
    "look up the model behind the profile, so every record fails if the profile runs a Claude, Nova, or Titan model. "
    "Grant the deployment's AWS credentials bedrock:GetInferenceProfile on the profile, and on a deployment with its "
    "own runtime endpoint or api_base also set aws_bedrock_control_plane_endpoint."
)


def _header_or_empty(headers: Headers, name: str) -> str:
    try:
        return headers[name]
    except KeyError:
        return ""


def _is_empty_s3_object_range_error(raw_response: Response) -> bool:
    if raw_response.status_code != 416:
        return False
    if raw_response.headers.get("Content-Range") == "bytes */0":
        return True
    try:
        error_xml: Final = ET.fromstring(raw_response.content)
    except ET.ParseError:
        return False
    return error_xml.findtext("ActualObjectSize") == "0"


def _retrieved_s3_file_size(raw_response: Response) -> int:
    status_code: Final = raw_response.status_code
    if _is_empty_s3_object_range_error(raw_response):
        return 0
    if status_code == 206:
        content_range: Final = _header_or_empty(raw_response.headers, "Content-Range")
        range_parts: Final = content_range.removeprefix("bytes 0-0/")
        if content_range.startswith("bytes 0-0/") and range_parts.isascii() and range_parts.isdigit():
            return int(range_parts)
        raise BedrockError(
            status_code=status_code,
            message=f"Invalid S3 Content-Range header: {content_range}",
            headers=raw_response.headers,
            response=raw_response,
        )
    if status_code == 200:
        content_length: Final = _header_or_empty(raw_response.headers, "Content-Length")
        if content_length.isascii() and content_length.isdigit():
            return int(content_length)
        raise BedrockError(
            status_code=status_code,
            message=f"Invalid S3 Content-Length header: {content_length}",
            headers=raw_response.headers,
            response=raw_response,
        )
    if status_code >= 400:
        raise BedrockError(
            status_code=status_code,
            message=raw_response.text,
            headers=raw_response.headers,
            response=raw_response,
        )
    raise BedrockError(
        status_code=status_code,
        message=f"S3 file retrieval returned HTTP {status_code}",
        headers=raw_response.headers,
        response=raw_response,
    )


class _SupportsRstrip(Protocol):
    def rstrip(self, chars: str, /) -> str: ...


class _S3DeleteContext(LiteLLMBaseModel):
    file_id: str = Field(min_length=1)


# litellm_params key carrying the size of the body uploaded to S3, handed from
# `transform_create_file_request` to `transform_create_file_response`.
UPLOAD_CONTENT_LENGTH_PARAM: Final = "_s3_upload_content_length"


def _frozen_mapping(items: Iterable[tuple[str, object]]) -> Mapping[str, object]:
    return MappingProxyType(dict(items))


_LITELLM_PARAMS_THE_MAPPER_TAKES: Final = frozenset({"allowed_openai_params"})
_MAPPED_PARAMS_THE_REQUEST_HANDLER_STRIPS: Final = frozenset({"json_mode"})


class _ParamsTheMapperOwns(ExtraItemsTypedDict, total=False, extra_items=object):
    pass


_UPLOAD_PARAMS: Final = TypeAdapter(dict[str, object])


def _upload_params(params: object) -> Mapping[str, object]:
    return _UPLOAD_PARAMS.validate_python(params) if isinstance(params, Mapping) else {}


def _upload_deployment_model_info(litellm_params: object) -> Mapping[str, object]:
    upload_params: Final = _upload_params(litellm_params)
    return deployment_model_info(upload_params) or deployment_model_info(
        _upload_params(upload_params.get("litellm_metadata"))
    )


def _is_providerless_profile_arn(model: str) -> bool:
    return (
        is_bedrock_application_inference_profile_arn(model)
        and BaseAWSLLM.get_bedrock_invoke_provider(_strip_llm_routing_prefix(model)) is None
    )


def _model_behind_target(target_model: str, litellm_params: Mapping[str, object]) -> str:
    behind: Final = model_behind_profile(target_model, _profile_lookup_params(litellm_params))
    if behind is None:
        verbose_logger.warning(PROFILE_RECORD_SHAPE_UNKNOWN_WARNING, target_model)
        return target_model
    return f"bedrock/{behind}"


_BEDROCK_NATIVE_BODY_KEYS: Final = frozenset({"anthropic_version", "inferenceConfig"})


def _is_bedrock_native_chat_body(body: Mapping[str, object]) -> bool:
    if not _BEDROCK_NATIVE_BODY_KEYS.isdisjoint(body):
        return True
    messages: Final = as_object_list(body.get("messages")) or ()
    return any(_has_untyped_content_part(message) for message in messages)


def _line_keeps_its_shape(
    record_kind: BedrockBatchRecordKind,
    body: Mapping[str, object],
    *,
    profile_arn: str | None,
    keep_openai_shape: bool,
) -> bool:
    if keep_openai_shape:
        return record_kind is not BedrockBatchRecordKind.EMBEDDING
    return profile_arn is not None and record_kind is BedrockBatchRecordKind.CHAT and _is_bedrock_native_chat_body(body)


def _has_untyped_content_part(message: object) -> bool:
    content: Final = as_object_list((as_str_mapping(message) or {}).get("content")) or ()
    return any(part is not None and "type" not in part for part in map(as_str_mapping, content))


def _profile_lookup_params(litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    api_key: Final = litellm_params.get("api_key")
    api_base: Final = litellm_params.get("api_base")
    return profile_lookup_params(
        litellm_params,
        {},
        api_key=api_key if isinstance(api_key, str) else None,
        api_base=api_base if isinstance(api_base, str) else None,
    )


def _invoke_route_model(model: str) -> str:
    return f"invoke/{_strip_llm_routing_prefix(model).removeprefix('invoke/')}"


def _strip_llm_routing_prefix(model: str) -> str:
    try:
        stripped_model, _, _, _ = get_llm_provider(model=model, custom_llm_provider=None)
    except Exception as e:
        verbose_logger.debug("Bedrock batch model %s names no provider LiteLLM can infer: %s", model, e)
        return model
    return stripped_model


_EmbeddingBatchInput: TypeAlias = (
    str | int | float | Sequence[str] | Sequence[int] | Sequence[Sequence[int]] | Mapping[str, object]
)


class _OpenAIBatchRecordBody(TypedDict, total=False):
    model: ReadOnly[str]
    prompt: ReadOnly[str | Sequence[str] | Sequence[int] | Sequence[Sequence[int]]]
    input: ReadOnly[_EmbeddingBatchInput]
    metadata: ReadOnly[Mapping[str, object]]


class _OpenAIBatchRecord(TypedDict, total=False):
    custom_id: ReadOnly[str]
    url: ReadOnly[str]
    body: ReadOnly[_OpenAIBatchRecordBody]


class _OpenAIBatchRecordFields(ExtraItemsTypedDict, total=False, extra_items=object):
    pass


_DECODED_JSON: Final = TypeAdapter(object)


class _BedrockBatchRecord(TypedDict):
    recordId: ReadOnly[str]
    modelInput: ReadOnly[Mapping[str, object]]


class _BedrockS3RequestParams(AwsAuthParams):
    """Typed view of the credential/region params the S3 GetObject path reads."""

    aws_region_name: str | None = None
    s3_region_name: str | None = None
    s3_endpoint_url: str | None = None
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None


@dataclass(frozen=True, slots=True)
class _S3RequestTarget:
    endpoint_url: str
    aws_region_name: str
    request_params: _BedrockS3RequestParams


def extract_s3_uri_from_file_id(file_id: str) -> str:
    """
    Resolve a Bedrock file id to its S3 URI.

    Accepts either a base64-encoded LiteLLM unified file id (whose decoded
    form carries `llm_output_file_id,s3://...`) or a direct `s3://` URI.
    """
    try:
        padded: Final = file_id + "=" * (-len(file_id) % 4)
        decoded: Final = base64.urlsafe_b64decode(padded).decode()

        if decoded.startswith(SpecialEnums.LITELM_MANAGED_FILE_ID_PREFIX.value):
            if "llm_output_file_id," in decoded:
                return decoded.split("llm_output_file_id,")[1].split(";")[0]
    except Exception:
        pass

    if file_id.startswith("s3://"):
        return file_id

    raise ValueError("file_id must be a managed LiteLLM S3 file id")


_S3_BUCKET_REQUIRED_ERROR: Final = (
    "S3 bucket_name is required. Pass 's3_bucket_name', set it in proxy config, "
    "or set AWS_S3_BUCKET_NAME for Bedrock file content retrieval."
)


def _s3_param(litellm_params: Mapping[str, object], key: str, env_var: str) -> str | None:
    value: Final = litellm_params.get(key)
    return value if isinstance(value, str) and value else os.getenv(env_var)


def _input_bucket_name(litellm_params: Mapping[str, object]) -> str | None:
    return _s3_param(litellm_params, "s3_bucket_name", "AWS_S3_BUCKET_NAME")


def _output_bucket_name(litellm_params: Mapping[str, object]) -> str | None:
    return _s3_param(litellm_params, "s3_output_bucket_name", "AWS_S3_OUTPUT_BUCKET_NAME")


def get_configured_s3_bucket_name(litellm_params: Mapping[str, object]) -> str:
    """
    Resolve the S3 bucket for Bedrock file operations: the call's ``s3_bucket_name``,
    else ``AWS_S3_BUCKET_NAME``. File ids are validated against this bucket.
    """
    bucket_name: Final = _input_bucket_name(litellm_params)
    if not bucket_name:
        raise ValueError(_S3_BUCKET_REQUIRED_ERROR)
    return bucket_name


def get_configured_s3_bucket_names(litellm_params: Mapping[str, object]) -> tuple[str, ...]:
    """
    Resolve the S3 buckets a Bedrock file id may live in.

    Bedrock batch outputs land in ``s3_output_bucket_name`` when it differs from
    the input bucket, so retrieval validates against both, plus the bucket LiteLLM
    recorded for a managed file uploaded or written to a request-chosen bucket.
    """
    input_bucket: Final = _input_bucket_name(litellm_params)
    output_bucket: Final = _output_bucket_name(litellm_params)
    stored_bucket: Final = litellm_params.get(STORED_S3_BUCKET_PARAM)
    buckets: Final = tuple(
        dict.fromkeys(
            bucket
            for bucket in (input_bucket, output_bucket, stored_bucket if isinstance(stored_bucket, str) else None)
            if bucket
        )
    )
    if not buckets:
        raise ValueError(_S3_BUCKET_REQUIRED_ERROR)
    return buckets


def _validate_file_id_against_configured_buckets(
    s3_uri: str,
    configured_bucket_names: tuple[str, ...],
    allow_legacy_cloud_file_ids: bool,
) -> tuple[str, str]:
    def validate_against(configured_bucket_name: str) -> tuple[str, str]:
        return validate_managed_cloud_file_id(
            file_id=s3_uri,
            scheme="s3://",
            configured_bucket_name=configured_bucket_name,
            allowed_object_prefixes=BEDROCK_MANAGED_S3_PREFIXES,
            allow_legacy_cloud_file_ids=allow_legacy_cloud_file_ids,
        )

    for candidate_bucket_name in configured_bucket_names[:-1]:
        with suppress(ValueError):
            return validate_against(candidate_bucket_name)
    return validate_against(configured_bucket_names[-1])


_REJECTED_FILE_ID_REQUEST_URL: Final = "https://litellm.ai"


def _rejected_file_id(reason: ValueError) -> BedrockError:
    return _client_error(str(reason))


def _client_error(message: str) -> BedrockError:
    return BedrockError(
        status_code=400,
        message=message,
        response=httpx.Response(
            status_code=400,
            text=message,
            request=httpx.Request(method="GET", url=_REJECTED_FILE_ID_REQUEST_URL),
        ),
    )


@dataclass(frozen=True, slots=True)
class _BatchInputLine:
    line_number: int
    record: _OpenAIBatchRecord


_BATCH_RECORD_CONVERSION_ERRORS: Final = (
    AttributeError,
    LookupError,
    NotImplementedError,
    TypeError,
    ValueError,
    AnthropicError,
    httpx.HTTPError,
    httpx.InvalidURL,
)
_LINE_CONVERSION_FAILURES: Final = (BadRequestError, *_BATCH_RECORD_CONVERSION_ERRORS)


def _batch_line_message(line_number: int, problem: str) -> str:
    return f"Batch input file line {line_number} {problem}"


def _batch_line_error(line_number: int, problem: str, model: str | None = None) -> BadRequestError:
    message: Final = _batch_line_message(line_number, problem)
    error: Final = BadRequestError(message=message, model=model, llm_provider="bedrock")
    error.message = message
    return error


_ERROR_NAME_PREFIXES: Final = re.compile(r"^(?:litellm\.\w+: )+")


def _conversion_problem(error: Exception) -> str:
    reason: Final = _ERROR_NAME_PREFIXES.sub("", str(error))
    return f"could not be converted to a Bedrock batch record: {reason}"


class _S3MediaInBatchRecord(ValueError):
    def __init__(self, s3_uris: tuple[str, ...]) -> None:
        super().__init__(
            f"has s3:// media URLs ({', '.join(s3_uris)}). "
            "LiteLLM does not accept s3:// media URLs in Bedrock batch files, so send the media inline as base64 data"
        )


_OPENAI_FORMAT_INVOKE_SERVICE_TIERS: Final = frozenset({"default", "flex", "priority"})


def _check_batch_record_service_tier(
    value: object, model: str, drop_params: bool, accepted_tiers: frozenset[str] = frozenset()
) -> None:
    import litellm

    if value is None or (isinstance(value, str) and value.lower() == "auto"):
        return
    if not (litellm.drop_params or drop_params):
        raise UnsupportedParamsError(
            message=(
                f"{model} batch records do not support service_tier={value!r}. "
                + (
                    f"Their InvokeModel body takes only {', '.join(sorted(accepted_tiers))}. "
                    if accepted_tiers
                    else "A Bedrock batch record for this model is an InvokeModel body, which takes no service tier. "
                )
                + "To drop unsupported params, set `litellm.drop_params = True`."
            ),
            status_code=400,
        )
    verbose_logger.warning("Dropping service_tier=%r from a %s batch record, since Bedrock rejects it.", value, model)


def _openai_format_batch_record_service_tier(value: object, model: str, drop_params: bool) -> Mapping[str, str]:
    tier: Final = bedrock_service_tier_name(value) if isinstance(value, str) else None
    if tier in _OPENAI_FORMAT_INVOKE_SERVICE_TIERS:
        return MappingProxyType({"service_tier": tier})
    _check_batch_record_service_tier(value, model, drop_params, _OPENAI_FORMAT_INVOKE_SERVICE_TIERS)
    return MappingProxyType({})


def _decode_batch_input(content: str | bytes) -> str:
    if isinstance(content, str):
        return content.removeprefix("\ufeff")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise _batch_line_error(content.count(b"\n", 0, e.start) + 1, f"is not valid UTF-8: {e.reason}") from e


def _load_batch_line(line_number: int, line: str) -> object:
    try:
        return _DECODED_JSON.validate_python(json.loads(line))
    except json.JSONDecodeError as e:
        raise _batch_line_error(
            line_number, f"is not valid JSON: {e.msg.removesuffix(' at')} at column {e.colno}"
        ) from e
    except (ValueError, RecursionError) as e:
        raise _batch_line_error(line_number, f"could not be parsed: {e}") from e


def _json_object(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, dict) else None


def _batch_json_object(line_number: int, line: str) -> _OpenAIBatchRecord:
    record: Final = _json_object(_load_batch_line(line_number, line))
    if record is None:
        raise _batch_line_error(line_number, "is not a JSON object")
    return _OpenAIBatchRecord(**_OpenAIBatchRecordFields(**record))


def _batch_body_problem(record: Mapping[str, object]) -> str | None:
    body: Final = _json_object(record.get("body"))
    if body is None:
        return "has a body that is missing or not a JSON object"
    if "model" in body and not isinstance(body["model"], str):
        return "has a body.model that is not a string"
    return None


def _batch_input_line(line_number: int, line: str) -> _BatchInputLine:
    record: Final = _batch_json_object(line_number, line)
    problem: Final = _batch_body_problem(record)
    if problem is not None:
        raise _batch_line_error(line_number, problem)
    return _BatchInputLine(line_number=line_number, record=record)


def _non_blank_lines(file_content: str) -> Iterator[tuple[int, str]]:
    numbered_lines: Final = enumerate(split_sse_lines(file_content), start=1)
    return ((line_number, line) for line_number, line in numbered_lines if line.strip())


def _parse_batch_jsonl(file_content: str) -> tuple[_BatchInputLine, ...]:
    return tuple(_batch_input_line(line_number, line) for line_number, line in _non_blank_lines(file_content))


def _batch_file_model(file_content: str) -> str | None:
    records: Final = tuple(
        _batch_json_object(line_number, line) for line_number, line in _non_blank_lines(file_content)
    )
    if not records:
        return None
    body: Final = _json_object(records[0].get("body"))
    model: Final = body.get("model") if body is not None else None
    return model if isinstance(model, str) else ""


def _batch_s3_object_name(model: str) -> str:
    safe_model: Final = sanitize_cloud_object_component(
        model.removeprefix("bedrock/").replace(":", "-"), fallback="model"
    )
    return f"{BEDROCK_MANAGED_S3_BATCH_PREFIX}{safe_model}-{uuid.uuid4()}.jsonl"


def _resolve_managed_s3_object(file_id: str, litellm_params: Mapping[str, object]) -> tuple[str, str]:
    configured_bucket_names: Final = get_configured_s3_bucket_names(litellm_params)
    allow_legacy_cloud_file_ids: Final = should_allow_legacy_cloud_file_ids(litellm_params)
    try:
        return _validate_file_id_against_configured_buckets(
            s3_uri=extract_s3_uri_from_file_id(file_id),
            configured_bucket_names=configured_bucket_names,
            allow_legacy_cloud_file_ids=allow_legacy_cloud_file_ids,
        )
    except ValueError as reason:
        raise _rejected_file_id(reason) from reason


def _relative_s3_object_key(
    bucket_name: str,
    object_key: str,
    litellm_params: Mapping[str, object],
) -> str:
    configured_bucket_prefixes: Final = tuple(
        split_configured_cloud_bucket_name(configured_bucket_name)
        for configured_bucket_name in get_configured_s3_bucket_names(litellm_params)
    )
    matching_prefixes: Final = tuple(
        configured_prefix
        for configured_bucket, configured_prefix in configured_bucket_prefixes
        if configured_bucket == bucket_name
        and (not configured_prefix or object_key.startswith(f"{configured_prefix}/"))
    )
    configured_prefix: Final = max(matching_prefixes, key=len, default="")
    return object_key[len(configured_prefix) + 1 :] if configured_prefix else object_key


_ANY_MANAGED_LISTING_PREFIX: Final = os.path.commonprefix(BEDROCK_MANAGED_S3_PREFIXES)
_MANAGED_LISTING_PREFIX_BY_PURPOSE: Final = MappingProxyType(
    {
        "batch": os.path.commonprefix((BEDROCK_MANAGED_S3_BATCH_PREFIX, BEDROCK_MANAGED_S3_UPLOAD_PREFIX)),
        "batch_output": BEDROCK_MANAGED_S3_OUTPUT_PREFIX,
    }
)


_EMPTY_LISTING_QUERY: Final = (("list-type", "2"), ("max-keys", "0"))


def _managed_listing_prefix(configured_prefix: str, purpose: str | None) -> str | None:
    managed_prefix: Final = _MANAGED_LISTING_PREFIX_BY_PURPOSE.get(purpose) if purpose else _ANY_MANAGED_LISTING_PREFIX
    if managed_prefix is None:
        return None
    return f"{configured_prefix}/{managed_prefix}" if configured_prefix else managed_prefix


def _listing_query(configured_prefix: str, purpose: str | None) -> tuple[tuple[str, str], ...]:
    listing_prefix: Final = _managed_listing_prefix(configured_prefix, purpose)
    if listing_prefix is None:
        return _EMPTY_LISTING_QUERY
    return (("list-type", "2"), ("prefix", listing_prefix))


def _requested_listing_purpose(litellm_params: Mapping[str, object]) -> str | None:
    requested_purpose: Final = litellm_params.get(LIST_FILES_PURPOSE_PARAM)
    return requested_purpose if isinstance(requested_purpose, str) else None


def _walked_listing_purpose(litellm_params: Mapping[str, object]) -> str | None:
    walked_purpose: Final = litellm_params.get(LIST_FILES_LOCATION_PARAM)
    return walked_purpose if isinstance(walked_purpose, str) else _requested_listing_purpose(litellm_params)


def _output_location_still_unlisted(litellm_params: Mapping[str, object]) -> bool:
    if _walked_listing_purpose(litellm_params) is not None:
        return False
    return _listing_bucket_name(litellm_params, "batch_output") != _listing_bucket_name(litellm_params, None)


def _listing_bucket_name(litellm_params: Mapping[str, object], purpose: str | None) -> str:
    if purpose != "batch_output":
        return get_configured_s3_bucket_name(litellm_params)
    return _output_bucket_name(litellm_params) or get_configured_s3_bucket_name(litellm_params)


def _listed_object_created_at(entry: ET.Element) -> int:
    last_modified: Final = entry.findtext("{*}LastModified")
    if not last_modified:
        return 0
    return int(datetime.fromisoformat(last_modified.replace("Z", "+00:00")).timestamp())


def _listed_managed_file(
    entry: ET.Element,
    bucket_name: str,
    configured_bucket_name: str,
    allow_legacy_cloud_file_ids: bool,
) -> OpenAIFileObject | None:
    object_key: Final = entry.findtext("{*}Key")
    if not object_key:
        return None
    file_id: Final = f"s3://{bucket_name}/{object_key}"
    try:
        validate_managed_cloud_file_id(
            file_id=file_id,
            scheme="s3://",
            configured_bucket_name=configured_bucket_name,
            allowed_object_prefixes=BEDROCK_MANAGED_S3_PREFIXES,
            allow_legacy_cloud_file_ids=allow_legacy_cloud_file_ids,
        )
    except ValueError:
        return None
    _, configured_prefix = split_configured_cloud_bucket_name(configured_bucket_name)
    relative_key: Final = object_key[len(configured_prefix) + 1 :] if configured_prefix else object_key
    return OpenAIFileObject(
        id=file_id,
        bytes=int(entry.findtext("{*}Size") or 0),
        created_at=_listed_object_created_at(entry),
        filename=posixpath.basename(object_key),
        object="file",
        purpose="batch_output" if relative_key.startswith(BEDROCK_MANAGED_S3_OUTPUT_PREFIX) else "batch",
        status="uploaded",
    )


def _uploaded_object_size(litellm_params: Mapping[str, object], response_headers: Mapping[str, str]) -> int:
    """
    S3 answers PutObject with an empty body, so the stored object size comes from the
    signed request recorded by `transform_create_file_request`, not the response headers.
    """
    uploaded_size: Final = litellm_params.get(UPLOAD_CONTENT_LENGTH_PARAM)
    if isinstance(uploaded_size, int):
        return uploaded_size
    response_content_length: Final = response_headers.get("Content-Length", "0")
    return (
        int(response_content_length) if response_content_length.isascii() and response_content_length.isdigit() else 0
    )


class BedrockFilesConfig(BaseAWSLLM, BaseFilesConfig):
    """
    Config for Bedrock Files - handles S3 uploads for Bedrock batch processing
    """

    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = BEDROCK_FILES_SESSION_POLICY

    def __init__(self):
        self.jsonl_transformation = BedrockJsonlFilesTransformation()
        super().__init__()

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.BEDROCK

    def is_retrieve_file_response_successful(self, response: httpx.Response) -> bool:
        return not httpx.codes.is_error(response.status_code) or _is_empty_s3_object_range_error(response)

    @property
    def file_upload_http_method(self) -> str:
        """
        Bedrock files are uploaded to S3, which requires PUT requests
        """
        return "PUT"

    def validate_environment(
        self,
        headers: MutableMapping[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: MutableMapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        result: Final[dict[str, object]] = {}
        result.update(headers)
        signed_headers: Final = litellm_params.pop(S3_SIGNED_REQUEST_HEADERS_PARAM, None)
        if isinstance(signed_headers, Mapping):
            result.update(signed_headers)  # any-ok: untyped handoff headers
        # otherwise no extra headers - AWS credentials are handled by BaseAWSLLM
        return result

    def _get_content_from_openai_file(self, openai_file_content: FileTypes) -> str:
        """
        Helper to extract content from various OpenAI file types and return as string.

        Handles:
        - Direct content (str, bytes, IO[bytes])
        - Tuple formats: (filename, content, [content_type], [headers])
        - PathLike objects
        """
        content: str | bytes = b""
        # Extract file content from tuple if necessary
        if isinstance(openai_file_content, tuple):
            # Take the second element which is always the file content
            file_content = openai_file_content[1]
        else:
            file_content = openai_file_content

        # Handle different file content types
        if isinstance(file_content, str):
            # String content can be used directly
            content = file_content
        elif isinstance(file_content, bytes):
            # Bytes content can be decoded
            content = file_content
        elif isinstance(file_content, PathLike):  # PathLike
            with open(str(file_content), "rb") as f:
                content = f.read()
        elif hasattr(file_content, "read"):  # IO[bytes]
            # File-like objects need to be read
            content = file_content.read()

        return _decode_batch_input(content)

    def get_object_name(self, extracted_file_data: ExtractedFileData, purpose: str) -> str:
        """
        Get the object name for the request
        """
        extracted_file_data_content: Final = extracted_file_data.get("content")

        if extracted_file_data_content is None:
            raise ValueError("file content is required")

        if purpose == "batch":
            ## 1. If jsonl, check if there's a model name
            file_content: Final = self._get_content_from_openai_file(extracted_file_data_content)
            batch_model: Final = _batch_file_model(file_content)
            if batch_model is not None:
                return _batch_s3_object_name(batch_model)

        ## 2. If not jsonl, store under a server-generated managed object name
        filename: Final = extracted_file_data.get("filename")
        return build_managed_cloud_object_name(
            prefix=BEDROCK_MANAGED_S3_UPLOAD_PREFIX,
            filename=filename,
            fallback_filename="file",
        )

    def get_complete_file_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: dict,
        data: CreateFileRequest,
    ) -> str:
        """
        Get the complete S3 URL for the file upload request
        """
        request_params: Final = merge_bedrock_aws_request_params(litellm_params, optional_params)
        bucket_name = litellm_params.get("s3_bucket_name") or os.getenv("AWS_S3_BUCKET_NAME")
        if not bucket_name:
            raise ValueError(
                "S3 bucket_name is required. Set 's3_bucket_name' in litellm_params or AWS_S3_BUCKET_NAME env var"
            )
        bucket_name, object_prefix = split_configured_cloud_bucket_name(bucket_name)

        s3_region_name: Final = litellm_params.get("s3_region_name") or optional_params.get("s3_region_name")
        aws_region_name: Final = s3_region_name or self._get_aws_region_name(request_params, model)

        file_data: Final = data.get("file")
        purpose: Final = data.get("purpose")
        if file_data is None:
            raise ValueError("file is required")
        if purpose is None:
            raise ValueError("purpose is required")
        extracted_file_data: Final = extract_file_data(file_data)
        object_name = self.get_object_name(extracted_file_data, purpose)
        if object_prefix:
            object_name = f"{object_prefix}/{object_name}"
        encoded_object_name: Final = encode_s3_object_key_for_url(object_name)

        # S3 endpoint URL format
        s3_endpoint_url: Final = require_attributes(
            request_params.get("s3_endpoint_url")
            or f"https://s3.{aws_region_name}.{get_aws_dns_suffix(aws_region_name)}",
            _SupportsRstrip,
            "rstrip",
        ).rstrip("/")

        return f"{s3_endpoint_url}/{bucket_name}/{encoded_object_name}"

    def get_supported_openai_params(self, model: str) -> list[OpenAICreateFileRequestOptionalParams]:
        return []

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        return optional_params

    # Providers whose InvokeModel body uses the Converse API format
    # (messages + inferenceConfig + image blocks). Nova is the primary
    # example; add others here as they adopt the same schema.
    CONVERSE_INVOKE_PROVIDERS = ("nova",)

    # OpenAI batch URLs that select which request shape a JSONL line carries.
    # Per the OpenAI Batch API spec every record carries a `url`, so we use it
    # as the authoritative routing signal instead of inferring from the
    # presence of `input` vs `prompt` vs `messages`.
    OPENAI_EMBEDDINGS_URL = "/v1/embeddings"
    OPENAI_TEXT_COMPLETIONS_URL = "/v1/completions"
    OPENAI_RESPONSES_URL = "/v1/responses"

    @staticmethod
    def _classify_batch_record(openai_jsonl_record: _OpenAIBatchRecord) -> BedrockBatchRecordKind:
        """
        Decide which OpenAI endpoint shape an OpenAI batch JSONL line carries.

        Precedence (strict - any recognized `url` short-circuits):
          1. A `url` matching a supported endpoint wins. Authoritative per the
             OpenAI Batch API spec, which requires it on every record.
          2. Any other non-empty `url` -> chat. We trust the caller's explicit
             signal rather than re-deriving it from the body, and an
             unexpectedly-shaped body fails cleanly inside the chat
             transformer instead of being silently misrouted.
          3. `url` missing/empty -> fall back to body shape. `messages` wins
             over the other keys so a malformed record carrying several of
             them keeps its conversation instead of having it dropped, and a
             bare `input` stays an embedding for backwards compatibility
             (that ambiguity with `/v1/responses` is only resolvable from
             `url`).
        """
        match openai_jsonl_record.get("url"):
            case BedrockFilesConfig.OPENAI_EMBEDDINGS_URL:
                return BedrockBatchRecordKind.EMBEDDING
            case BedrockFilesConfig.OPENAI_TEXT_COMPLETIONS_URL:
                return BedrockBatchRecordKind.TEXT_COMPLETION
            case BedrockFilesConfig.OPENAI_RESPONSES_URL:
                return BedrockBatchRecordKind.RESPONSES
            case None | "":
                pass
            case _:
                return BedrockBatchRecordKind.CHAT

        body: Final = openai_jsonl_record.get("body")
        if not isinstance(body, Mapping):
            return BedrockBatchRecordKind.CHAT
        if "messages" in body:
            return BedrockBatchRecordKind.CHAT
        if "prompt" in body:
            return BedrockBatchRecordKind.TEXT_COMPLETION
        if "input" in body:
            return BedrockBatchRecordKind.EMBEDDING
        return BedrockBatchRecordKind.CHAT

    # Identifier for the Bedrock Titan v2 InvokeModel body schema as stored
    # in `model_prices_and_context_window.json`. Centralized so future
    # embedding-schema variants can add their own value
    # (e.g. `cohere_v3`, `titan_g1`, `titan_multimodal`) without touching
    # the detection logic.
    _TITAN_V2_INVOCATION_SCHEMA = "titan_v2"

    # Substring marker used as a fallback when the registry can't resolve
    # the model id - notably cross-region inference profile prefixes
    # (`us.amazon.titan-embed-text-v2:0`) and Bedrock ARN forms, which
    # `get_model_info` doesn't normalize today.
    _TITAN_V2_EMBED_MODEL_MARKER = "titan-embed-text-v2"

    # Nested field name under `provider_specific_entry` that identifies the
    # Bedrock InvokeModel body schema for batch inference.
    # `provider_specific_entry` is the registry's escape hatch for fields
    # `get_model_info` doesn't promote to top-level - exactly what we need
    # here. Documented in the `sample_spec` entry of
    # `model_prices_and_context_window.json` and surfaced by
    # `get_model_info` (see `ModelInfo.provider_specific_entry`).
    _BEDROCK_INVOCATION_SCHEMA_FIELD = "bedrock_invocation_schema"

    @staticmethod
    def _is_titan_v2_embed_model(model: str) -> bool:
        """
        True iff `model` refers to Amazon Titan Text Embeddings V2.

        Resolution order:
          1. `model_prices_and_context_window.json` via `get_model_info`.
             The Titan v2 registry entry carries an explicit
             `provider_specific_entry.bedrock_invocation_schema` discriminator
             (`"titan_v2"`). When the registry resolves the id we trust that
             field as the source of truth - no hardcoded model-id comparison
             needed.
          2. Substring fallback (`titan-embed-text-v2` followed by `:`, `/`,
             or end-of-string) for ids the registry can't normalize. This
             catches cross-region inference profile prefixes
             (`us.amazon.titan-embed-text-v2:0`) and Bedrock ARN forms; the
             marker boundary check rejects lookalikes like
             `titan-embed-text-v20` or `titan-embed-text-v2-experimental`.

        Tolerant of common id shapes:
          - "amazon.titan-embed-text-v2:0"
          - "bedrock/amazon.titan-embed-text-v2:0"
          - "us.amazon.titan-embed-text-v2:0" (cross-region inference profile)
          - ARN forms ending in ".../amazon.titan-embed-text-v2:0"
        """
        # Registry-driven path: when get_model_info resolves the id we trust
        # the registry's discriminator. A resolved id with a different (or
        # absent) schema value here is intentionally not given a substring
        # second-chance - the registry is authoritative for ids it knows.
        registry_schema: Final = BedrockFilesConfig._lookup_provider_specific_field(
            model, BedrockFilesConfig._BEDROCK_INVOCATION_SCHEMA_FIELD
        )
        if registry_schema is not None:
            return registry_schema == BedrockFilesConfig._TITAN_V2_INVOCATION_SCHEMA

        # Registry silence -> substring fallback for unmapped ids only.
        normalized = model.lower()
        normalized = normalized.removeprefix("bedrock/")
        marker: Final = BedrockFilesConfig._TITAN_V2_EMBED_MODEL_MARKER
        idx: Final = normalized.find(marker)
        if idx < 0:
            return False
        end: Final = idx + len(marker)
        return end == len(normalized) or normalized[end] in (":", "/")

    @staticmethod
    def _lookup_provider_specific_field(model_id: str, field: str) -> str | None:
        """
        Read a nested string field from the registry entry's
        `provider_specific_entry` dict via `litellm.get_model_info`.

        Returns the field's string value when:
          - the registry resolves `model_id`,
          - the entry exposes `provider_specific_entry` as a dict, and
          - that dict has `field` mapped to a non-empty string.
        Otherwise returns `None`.

        Isolating this means feature detectors (Titan v2 today, future
        Cohere Embed / Nova Multimodal branches) share one defensive
        try/except shape instead of duplicating it. The `None` return
        covers every realistic failure mode: `get_model_info` raises
        (cross-region profile prefixes, Bedrock ARN forms, unreleased
        models), returns a non-dict, has no `provider_specific_entry`, or
        the requested field is missing / non-string / empty.
        """
        try:
            from litellm import get_model_info

            info: Final = get_model_info(model_id)
        except Exception:
            return None
        if not isinstance(info, dict):
            return None
        provider_specific: Final = info.get("provider_specific_entry")
        if not isinstance(provider_specific, dict):
            return None
        value: Final = provider_specific.get(field)
        return value if isinstance(value, str) and value else None

    @staticmethod
    def _coerce_embedding_input_to_string(raw_input: _EmbeddingBatchInput | None, model: str = "") -> str:
        """
        Normalize an OpenAI /v1/embeddings `input` field into the single
        string that Bedrock Titan v2 InvokeModel expects in `inputText`.

        Accepts: a string, or a single-element list containing one string.
        Rejects (with actionable messages):
          - None / missing -> ValueError
          - Multi-element string lists -> ValueError, prompts caller to
            emit one JSONL line per input
          - Pre-tokenized inputs (List[int], List[List[int]]) -> NotImplementedError
          - Any other type -> ValueError

        Extracted so the validation can be exercised in isolation and so
        future embedding-provider branches (Titan G1, Cohere) can reuse it
        without duplicating the type-shaping logic.
        """
        if raw_input is None:
            raise ValueError(f"Embedding batch record is missing required `input` field: model={model}")

        # Bedrock InvokeModel for Titan v2 takes exactly one string `inputText`
        # per call. Pre-tokenized inputs and multi-element string lists are
        # explicitly unsupported so callers emit one JSONL line per embedding
        # instead of relying on us to silently fan out or concatenate.
        if isinstance(raw_input, list):
            if len(raw_input) == 1:
                candidate = raw_input[0]
            else:
                raise ValueError(
                    "Bedrock batch embedding requires one input per JSONL "
                    "record. Got a list with "
                    f"{len(raw_input)} items for model={model}; emit one "
                    "JSONL line per input string instead."
                )
        else:
            candidate = raw_input

        # Catches pre-tokenized inputs (List[int] from OpenAI spec, or a
        # single int slipping past the list-unwrap above).
        # NOTE: bool is a subclass of int but treating True/False as a token
        # is meaningless either way, so the broad check is fine.
        if isinstance(candidate, (list, int)):
            raise NotImplementedError(
                "Bedrock Titan v2 batch embedding does not support "
                "pre-tokenized integer inputs. Pass `input` as a string "
                f"(model={model})."
            )
        if not isinstance(candidate, str):
            raise ValueError(
                "Bedrock batch embedding `input` must be a string (or a "
                "single-element list of strings). Got type "
                f"{type(candidate).__name__} for model={model}."
            )
        return candidate

    def _map_openai_embedding_to_bedrock_params(
        self,
        openai_request_body: _OpenAIBatchRecordBody,
        model: str,
    ) -> dict[str, object]:
        """
        Transform an OpenAI /v1/embeddings request body into the
        Bedrock InvokeModel `modelInput` for embedding models that AWS
        supports via batch inference (CreateModelInvocationJob).

        Currently routes Amazon Titan Text Embeddings V2 only; other
        embedding providers (Titan G1, Titan Multimodal, Cohere Embed,
        Nova Multimodal Embeddings) raise NotImplementedError until they
        get a dedicated branch. Splitting them keeps PR scope tight and
        lets each model's request schema be exercised by its own tests.

        AWS docs (Titan v2 InvokeModel body):
        https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html
        """
        from litellm.llms.bedrock.embed.amazon_titan_v2_transformation import (
            AmazonTitanV2Config,
        )

        if not self._is_titan_v2_embed_model(model):
            # Refuse early instead of silently shaping the body for the wrong
            # provider. The synchronous /v1/embeddings path supports more
            # models, but each has a different InvokeModel schema; mapping
            # them here without dedicated tests would risk corrupt batches.
            raise NotImplementedError(
                "Bedrock batch embedding currently supports only Amazon "
                "Titan Text Embeddings V2 (model id contains "
                f"'titan-embed-text-v2'). Got model={model!r}. Track other "
                "embedding models in https://github.com/BerriAI/litellm/issues."
            )

        input_text: Final = self._coerce_embedding_input_to_string(openai_request_body.get("input"), model=model)

        # Map OpenAI-style params (dimensions, encoding_format) onto the
        # Titan v2 schema (dimensions, embeddingTypes) via the embed config
        # so this stays in sync with the synchronous /v1/embeddings path.
        non_default_params: Final = {k: v for k, v in openai_request_body.items() if k not in ("model", "input")}
        titan_config: Final = AmazonTitanV2Config()
        inference_params: Final = titan_config.map_openai_params(
            non_default_params=non_default_params,
            optional_params={},
        )
        return dict(titan_config.transform_request(input=input_text, inference_params=inference_params))

    @staticmethod
    def _transform_text_completion_body_to_chat_body(
        openai_request_body: _OpenAIBatchRecordBody,
    ) -> Mapping[str, object]:
        """
        Rewrite an OpenAI `/v1/completions` batch body as a Chat Completions body.

        Bedrock batch `modelInput` is the model's InvokeModel/Converse body, and
        no Bedrock batch model takes a bare `prompt`, so the wrapping that
        `litellm.text_completion` does in real time has to happen here too.
        """
        prompt: Final = openai_request_body.get("prompt")
        if prompt is None:
            raise ValueError(
                "Batch record for /v1/completions is missing required `prompt` field: "
                f"model={openai_request_body.get('model', '')}"
            )
        return _frozen_mapping(
            chain(
                ((key, value) for key, value in openai_request_body.items() if key != "prompt"),
                (("messages", text_completion_prompt_to_messages(prompt)),),
            )
        )

    @staticmethod
    def _transform_responses_body_to_chat_body(
        openai_request_body: _OpenAIBatchRecordBody, drop_params: bool
    ) -> Mapping[str, object]:
        """
        Rewrite an OpenAI `/v1/responses` batch body as a Chat Completions body.

        Delegates to the same Responses-to-Chat bridge the real-time path uses
        for providers without a native Responses API (which is every Bedrock
        model), so `input`, `instructions`, `max_output_tokens` and the tool
        params translate identically in batch and real time.
        """
        return responses_batch_body_to_chat_body(openai_request_body, drop_params=drop_params)

    @staticmethod
    def _transform_batch_body_to_chat_body(
        openai_request_body: _OpenAIBatchRecordBody,
        record_kind: BedrockBatchRecordKind,
        drop_params: bool,
    ) -> Mapping[str, object]:
        """
        Normalize a non-embedding batch body to the Chat Completions shape the
        per-provider Bedrock transformations expect.
        """
        match record_kind:
            case BedrockBatchRecordKind.TEXT_COMPLETION:
                return BedrockFilesConfig._transform_text_completion_body_to_chat_body(openai_request_body)
            case BedrockBatchRecordKind.RESPONSES:
                return BedrockFilesConfig._transform_responses_body_to_chat_body(openai_request_body, drop_params)
            case BedrockBatchRecordKind.CHAT:
                return openai_request_body
            case BedrockBatchRecordKind.EMBEDDING:
                raise ValueError("Embedding batch records do not have a chat-completion equivalent")

    def _map_openai_to_bedrock_params(
        self,
        openai_request_body: Mapping[str, Any],
        model: str,
        provider: str | None = None,
        model_info: Mapping[str, object] | None = None,
        deployment_drop_params: object = None,
        profile_arn: str | None = None,
    ) -> dict[str, object]:
        """
        Transform OpenAI request body to Bedrock-compatible modelInput
        parameters using existing transformation logic.

        Routes to the correct per-provider transformation so that the
        resulting dict matches the InvokeModel body that Bedrock expects
        for batch inference.
        """
        from litellm.types.utils import LlmProviders

        messages: Final = map_developer_role_to_system_role(openai_request_body.get("messages", []))
        request_params: Final[Mapping[str, object]] = openai_request_body
        optional_params: Final = {k: v for k, v in request_params.items() if k not in ["model", "messages"]}
        drop_params: Final = row_or_deployment_drop_params(openai_request_body, deployment_drop_params)
        hosted_mcp_remedy: Final = hosted_mcp_batch_row_remedy(request_params.get("drop_params"))
        requested_service_tier: Final = REQUEST_PARAMS.validate_python(optional_params).get("service_tier")

        # --- Anthropic: use existing AmazonAnthropicClaudeConfig ---
        if provider == LlmProviders.ANTHROPIC:
            from litellm.llms.anthropic.chat.transformation import without_malformed_thinking_blocks
            from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
                AmazonAnthropicClaudeConfig,
            )

            _check_batch_record_service_tier(requested_service_tier, model, drop_params)
            config: Final = AmazonAnthropicClaudeConfig()
            litellm_params: Final = {
                "model_info": {
                    "supports_native_structured_output": bedrock_batch_record_takes_native_output(
                        _invoke_route_model(
                            model if profile_arn is None else bedrock_batch_structured_output_model(profile_arn, model)
                        ),
                        optional_params.get("response_format"),
                        model_info,
                    )
                }
            }
            mapped_params = get_optional_params(
                model=_invoke_route_model(model),
                custom_llm_provider="bedrock",
                messages=messages,
                model_info=deployment_model_info(litellm_params),
                drop_params=drop_params,
                **_ParamsTheMapperOwns(
                    **tool_params_without_hosted_mcp(
                        {
                            k: v
                            for k, v in optional_params.items()
                            if k not in ("drop_params", "service_tier")
                            and (not is_litellm_owned_kwarg(k) or k in _LITELLM_PARAMS_THE_MAPPER_TAKES)
                        },
                        model=model,
                        route="bedrock",
                        drop_params=drop_params,
                        remedy=hosted_mcp_remedy,
                        handling="drops",
                    )
                ),
            )
            return config.transform_request(
                model=model,
                messages=[without_malformed_thinking_blocks(message) for message in messages]
                if drop_params
                else messages,
                optional_params={
                    k: v for k, v in mapped_params.items() if k not in _MAPPED_PARAMS_THE_REQUEST_HANDLER_STRIPS
                },
                litellm_params=dict(litellm_params),
                headers={},
            )

        # --- Converse API providers (e.g. Nova): use AmazonConverseConfig
        #     to correctly convert image_url blocks to Bedrock image format
        #     and wrap inference params inside inferenceConfig. ---
        if provider in self.CONVERSE_INVOKE_PROVIDERS:
            from litellm.llms.bedrock.chat.converse_transformation import (
                AmazonConverseConfig,
            )

            s3_uris: Final = s3_media_uris(openai_request_body)
            if s3_uris:
                raise _S3MediaInBatchRecord(s3_uris)
            _check_batch_record_service_tier(requested_service_tier, model, drop_params)
            converse_config: Final = AmazonConverseConfig()
            converse_params: Final = tool_params_without_hosted_mcp(
                {
                    k: v
                    for k, v in optional_params.items()
                    if k not in ("requestMetadata", "drop_params", "service_tier")
                },
                model=model,
                route="bedrock",
                drop_params=drop_params,
                remedy=hosted_mcp_remedy,
                handling="drops",
            )
            mapped_params = converse_config.map_openai_params(
                non_default_params=converse_params,
                optional_params={},
                model=model,
                drop_params=drop_params,
            )
            return converse_config.transform_request(
                model=model,
                messages=messages,
                optional_params=mapped_params,
                litellm_params={"drop_params": drop_params},
                headers={},
            )

        # --- All other providers: passthrough (OpenAI-compatible models
        #     like openai.gpt-oss-*, qwen, deepseek, etc.) ---
        return {
            "messages": messages,
            **tool_params_without_hosted_mcp(
                {k: v for k, v in optional_params.items() if k not in ("drop_params", "service_tier")},
                model=model,
                route="bedrock",
                drop_params=drop_params,
                remedy=hosted_mcp_remedy,
                handling="drops",
            ),
            **_openai_format_batch_record_service_tier(requested_service_tier, model, drop_params),
        }

    def _resolve_batch_record_model_and_provider(
        self,
        record_model: str,
        target_model: str,
        record_provider: BEDROCK_INVOKE_PROVIDERS_LITERAL | None,
    ) -> tuple[str, BEDROCK_INVOKE_PROVIDERS_LITERAL | None]:
        if record_provider is not None or not target_model:
            return record_model, record_provider
        target_provider: Final = self.get_bedrock_invoke_provider(_strip_llm_routing_prefix(target_model))
        if target_provider is None:
            return record_model, record_provider
        return target_model, target_provider

    def _transform_openai_jsonl_content_to_bedrock_jsonl_content(
        self, openai_jsonl_content: Sequence[_OpenAIBatchRecord], target_model: str = ""
    ) -> list[_BedrockBatchRecord]:
        """
        Transforms OpenAI JSONL content to Bedrock batch format

        Bedrock batch format: { "recordId": "alphanumeric string", "modelInput": {JSON body} }
        Example:
        {
            "recordId": "CALL0000001",
            "modelInput": {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1024,
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Hello"}]
                    }
                ]
            }
        }
        """
        return [
            self._transform_openai_batch_record(idx, openai_record, target_model)
            for idx, openai_record in enumerate(openai_jsonl_content)
        ]

    def transform_batch_input_lines(
        self,
        batch_input_lines: Sequence[_BatchInputLine],
        target_model: str = "",
        model_info: Mapping[str, object] | None = None,
        deployment_drop_params: object = None,
        profile_arn: str | None = None,
    ) -> tuple[_BedrockBatchRecord, ...]:
        return tuple(
            self._transform_batch_input_line(
                idx, batch_input_line, target_model, model_info, deployment_drop_params, profile_arn
            )
            for idx, batch_input_line in enumerate(batch_input_lines)
        )

    def _transform_batch_input_line(
        self,
        idx: int,
        batch_input_line: _BatchInputLine,
        target_model: str,
        model_info: Mapping[str, object] | None,
        deployment_drop_params: object,
        profile_arn: str | None,
    ) -> _BedrockBatchRecord:
        try:
            return self._transform_openai_batch_record_or_keep_openai_shape(
                idx, batch_input_line, target_model, model_info, deployment_drop_params, profile_arn
            )
        except _S3MediaInBatchRecord as e:
            raise _batch_line_error(batch_input_line.line_number, str(e), target_model) from e
        except BadRequestError as e:
            e.message = _batch_line_message(batch_input_line.line_number, _conversion_problem(e))
            raise
        except _BATCH_RECORD_CONVERSION_ERRORS as e:
            raise _batch_line_error(batch_input_line.line_number, _conversion_problem(e), target_model) from e

    def _transform_openai_batch_record_or_keep_openai_shape(
        self,
        idx: int,
        batch_input_line: _BatchInputLine,
        target_model: str,
        model_info: Mapping[str, object] | None,
        deployment_drop_params: object,
        profile_arn: str | None,
    ) -> _BedrockBatchRecord:
        try:
            return self._transform_openai_batch_record(
                idx,
                batch_input_line.record,
                target_model,
                model_info,
                deployment_drop_params=deployment_drop_params,
                profile_arn=profile_arn,
            )
        except _LINE_CONVERSION_FAILURES as e:
            if profile_arn is None:
                raise
            kept: Final = self._transform_openai_batch_record(
                idx,
                batch_input_line.record,
                target_model,
                model_info,
                deployment_drop_params=deployment_drop_params,
                profile_arn=profile_arn,
                keep_openai_shape=True,
            )
            verbose_logger.warning(
                PROFILE_LINE_KEEPS_OPENAI_SHAPE_WARNING,
                batch_input_line.line_number,
                profile_arn,
                type(e).__name__,
            )
            return kept

    def _transform_openai_batch_record(
        self,
        idx: int,
        openai_record: _OpenAIBatchRecord,
        target_model: str,
        model_info: Mapping[str, object] | None = None,
        deployment_drop_params: object = None,
        profile_arn: str | None = None,
        keep_openai_shape: bool = False,
    ) -> _BedrockBatchRecord:
        import litellm

        openai_body: Final = openai_record.get("body", {})
        record_model: Final = openai_body.get("model", "")
        resolved_model: Final = litellm.model_alias_map.get(record_model, record_model)
        record_kind: Final = self._classify_batch_record(openai_record)
        record_provider: Final = self.get_bedrock_invoke_provider(_strip_llm_routing_prefix(resolved_model))
        model_for_transform, provider = (
            (resolved_model, None)
            if record_provider is None
            and _line_keeps_its_shape(
                record_kind, openai_body, profile_arn=profile_arn, keep_openai_shape=keep_openai_shape
            )
            else self._resolve_batch_record_model_and_provider(
                record_model=resolved_model, target_model=target_model, record_provider=record_provider
            )
        )

        # Route to the embedding transformer when the OpenAI batch line
        # targets /v1/embeddings; every other endpoint shape is normalized
        # to chat completions first. We branch here (rather than inside
        # `_map_openai_to_bedrock_params`) so the chat helper keeps its
        # narrow contract and the embedding helper can evolve independently.
        model_input: Final = (
            self._map_openai_embedding_to_bedrock_params(openai_request_body=openai_body, model=model_for_transform)
            if record_kind is BedrockBatchRecordKind.EMBEDDING
            else self._map_openai_to_bedrock_params(
                openai_request_body=self._transform_batch_body_to_chat_body(
                    openai_body,
                    record_kind,
                    row_or_deployment_drop_params(openai_body, deployment_drop_params),
                ),
                model=model_for_transform,
                provider=provider,
                model_info=model_info,
                deployment_drop_params=deployment_drop_params,
                profile_arn=profile_arn if record_provider is None else None,
            )
        )
        return _BedrockBatchRecord(
            recordId=openai_record.get("custom_id", f"CALL{str(idx).zfill(7)}"),
            modelInput=model_input,
        )

    def transform_openai_jsonl_content_to_bedrock_jsonl_content(
        self,
        openai_jsonl_content: Sequence[_OpenAIBatchRecord],
        target_model: str = "",
    ) -> list[_BedrockBatchRecord]:  # mutable-ok: mirrors override contract
        return self._transform_openai_jsonl_content_to_bedrock_jsonl_content(openai_jsonl_content, target_model)

    def transform_create_file_request(
        self,
        model: str,
        create_file_data: CreateFileRequest,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
    ) -> bytes | str | dict[str, object]:
        """
        Transform file request and return a pre-signed request for S3.
        This keeps the HTTP handler clean by doing all the signing here.
        """
        file_data: Final = create_file_data.get("file")
        if file_data is None:
            raise ValueError("file is required")
        extracted_file_data: Final = extract_file_data(file_data)
        extracted_file_data_content: Final = extracted_file_data.get("content")

        if extracted_file_data_content is None:
            raise ValueError("file content is required")

        # Get and transform the file content
        if FilesAPIUtils.is_batch_jsonl_file(
            create_file_data=create_file_data,
            extracted_file_data=extracted_file_data,
        ):
            ## Transform JSONL content to Bedrock format
            original_file_content: Final = self._get_content_from_openai_file(extracted_file_data_content)
            batch_input_lines: Final = _parse_batch_jsonl(original_file_content)
            litellm_params_model: Final = litellm_params.get("model")
            target_model: Final = model or (litellm_params_model if isinstance(litellm_params_model, str) else "")
            profile_target: Final = _is_providerless_profile_arn(target_model)
            bedrock_jsonl_content: Final = self.transform_batch_input_lines(
                batch_input_lines,
                target_model=_model_behind_target(target_model, litellm_params) if profile_target else target_model,
                model_info=_upload_deployment_model_info(litellm_params),
                deployment_drop_params=litellm_params.get("drop_params"),
                profile_arn=target_model if profile_target else None,
            )
            file_content = "\n".join(json.dumps(item) for item in bedrock_jsonl_content)
        elif isinstance(extracted_file_data_content, bytes):
            file_content = extracted_file_data_content.decode("utf-8")
        elif isinstance(extracted_file_data_content, str):
            file_content = extracted_file_data_content
        else:
            raise ValueError("Unsupported file content type")

        # Get the S3 URL for upload
        api_base: Final = self.get_complete_file_url(
            api_base=None,
            api_key=None,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
            data=create_file_data,
        )

        # s3_region_name always wins for S3 operations (same priority as in
        # get_complete_file_url above). Overwrite aws_region_name unconditionally,
        # after the deployment-credential merge, so the SigV4 region matches the
        # URL region, avoiding SignatureDoesNotMatch.
        merged_params: Final = merge_bedrock_aws_request_params(litellm_params, optional_params)
        s3_region_name: Final = litellm_params.get("s3_region_name") or optional_params.get("s3_region_name")
        request_params: Final = (
            {**merged_params, "aws_region_name": s3_region_name} if s3_region_name else merged_params
        )

        # Sign the request and return a pre-signed request object
        signed_headers, signed_body = self._sign_s3_request(
            content=file_content,
            api_base=api_base,
            optional_params=request_params,
            s3_encryption_key_id=resolve_s3_encryption_key_id(
                litellm_params=litellm_params,
                optional_params=request_params,
            ),
        )

        litellm_params["upload_url"] = api_base
        upload_content_length: Final = len(file_content.encode("utf-8"))
        litellm_params[UPLOAD_CONTENT_LENGTH_PARAM] = upload_content_length  # rebind-ok: same handoff as upload_url

        # Return a dict that tells the HTTP handler exactly what to do
        return {
            "method": "PUT",
            "url": api_base,
            "headers": signed_headers,
            "data": signed_body or file_content,
        }

    def _sign_s3_request(
        self,
        content: str,
        api_base: str,
        optional_params: dict[str, object],
        s3_encryption_key_id: str | None = None,
    ) -> tuple[dict[str, object], str]:
        """
        Sign S3 PUT request using the same proven logic as S3Logger.
        Reuses the exact pattern from litellm/integrations/s3_v2.py
        """
        try:
            import hashlib

            import requests
            from botocore.auth import S3SigV4Auth
            from botocore.awsrequest import AWSRequest
        except ImportError:
            raise ImportError("Missing boto3 to call bedrock. Run 'pip install boto3'.")

        aws_region_name: Final = self._get_aws_region_name(optional_params=optional_params, model="")
        credentials: Final = self.resolve_s3_credentials(optional_params, aws_region_name)

        # Calculate SHA256 hash of the content (REQUIRED for S3)
        content_hash: Final = hashlib.sha256(content.encode("utf-8")).hexdigest()

        # Prepare headers with required S3 headers (same as s3_v2.py)
        sse_headers: Final = (
            MappingProxyType(
                {
                    "x-amz-server-side-encryption": "aws:kms",
                    "x-amz-server-side-encryption-aws-kms-key-id": s3_encryption_key_id,
                }
            )
            if s3_encryption_key_id
            else MappingProxyType({})
        )
        request_headers: Final = MappingProxyType(
            {
                "Content-Type": "application/json",  # JSONL files are JSON content
                "x-amz-content-sha256": content_hash,  # REQUIRED by S3
                "Content-Language": "en",
                "Cache-Control": "private, immutable, max-age=31536000, s-maxage=0",
                **sse_headers,
            }
        )

        # Use requests.Request to prepare the request (same pattern as s3_v2.py)
        req: Final = requests.Request("PUT", api_base, data=content, headers=request_headers)
        prepped: Final = req.prepare()

        # Sign the request with S3 service
        aws_request: Final = AWSRequest(
            method=prepped.method,
            url=prepped.url,
            data=prepped.body,
            headers=prepped.headers,
        )

        # Get region name for non-LLM API calls (same as s3_v2.py)
        signing_region: Final = self.get_aws_region_name_for_non_llm_api_calls(aws_region_name=aws_region_name)

        S3SigV4Auth(credentials, "s3", signing_region).add_auth(aws_request)

        # Return signed headers and body
        signed_body = aws_request.body
        if isinstance(signed_body, bytes):
            signed_body = signed_body.decode("utf-8")
        elif signed_body is None:
            signed_body = content  # Fallback to original content

        return dict(aws_request.headers), signed_body

    def _convert_https_url_to_s3_uri(self, https_url: str) -> tuple[str, str]:
        """
        Convert HTTPS S3 URL to s3:// URI format.

        Args:
            https_url: HTTPS S3 URL (e.g., "https://s3.us-west-2.amazonaws.com/bucket/key")

        Returns:
            Tuple of (s3_uri, filename)

        Example:
            Input: "https://s3.us-west-2.amazonaws.com/litellm-proxy/file.jsonl"
            Output: ("s3://litellm-proxy/file.jsonl", "file.jsonl")
        """
        import re

        # Match HTTPS S3 URL patterns
        # Pattern 1: https://s3.region.amazonaws.com/bucket/key
        # Pattern 2: https://bucket.s3.region.amazonaws.com/key

        pattern1: Final = r"https://s3\.([^.]+)\.amazonaws\.com/([^/]+)/(.+)"
        pattern2: Final = r"https://([^.]+)\.s3\.([^.]+)\.amazonaws\.com/(.+)"

        match1: Final = re.match(pattern1, https_url)
        match2: Final = re.match(pattern2, https_url)

        if match1:
            # Pattern: https://s3.region.amazonaws.com/bucket/key
            region, bucket, key = match1.groups()
            key = unquote(key)
            s3_uri = f"s3://{bucket}/{key}"
        elif match2:
            # Pattern: https://bucket.s3.region.amazonaws.com/key
            bucket, region, key = match2.groups()
            key = unquote(key)
            s3_uri = f"s3://{bucket}/{key}"
        else:
            # Fallback: try to extract bucket and key from URL path
            from urllib.parse import urlparse

            parsed: Final = urlparse(https_url)
            path_parts: Final = parsed.path.lstrip("/").split("/", 1)
            if len(path_parts) >= 2:
                bucket, key = path_parts[0], path_parts[1]
                key = unquote(key)
                s3_uri = f"s3://{bucket}/{key}"
            else:
                raise ValueError(f"Unable to parse S3 URL: {https_url}")

        # Extract filename from key
        filename: Final = key.split("/")[-1] if "/" in key else key

        return s3_uri, filename

    def transform_create_file_response(
        self,
        model: str | None,
        raw_response: Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: dict,
    ) -> OpenAIFileObject:
        """
        Transform S3 File upload response into OpenAI-style FileObject
        """
        # Use the actual upload URL that was used for the S3 upload
        upload_url: Final = litellm_params.get("upload_url")
        file_id: str = ""
        filename: str = ""
        if upload_url:
            # Convert HTTPS S3 URL to s3:// URI format
            file_id, filename = self._convert_https_url_to_s3_uri(upload_url)

        return OpenAIFileObject(
            purpose="batch",  # Default purpose for Bedrock files
            id=file_id,
            filename=filename,
            created_at=int(time.time()),  # Current timestamp
            status="uploaded",
            bytes=_uploaded_object_size(litellm_params=litellm_params, response_headers=raw_response.headers),
            object="file",
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | Headers
    ) -> BaseLLMException:
        return BedrockError(status_code=status_code, message=error_message, headers=headers)

    def transform_retrieve_file_request(
        self,
        file_id: str,
        optional_params: Mapping[str, object],
        litellm_params: MutableMapping[str, object],
    ) -> tuple[str, dict[str, str]]:
        """Prepare a ranged S3 GET for file retrieval."""
        bucket_name, object_key = _resolve_managed_s3_object(file_id=file_id, litellm_params=litellm_params)
        relative_key: Final = _relative_s3_object_key(
            bucket_name=bucket_name,
            object_key=object_key,
            litellm_params=litellm_params,
        )
        url, params = self._transform_s3_file_request(
            file_id=file_id,
            method="GET",
            optional_params=optional_params,
            litellm_params=litellm_params,
        )
        signed_headers_object: Final = litellm_params.get(S3_SIGNED_REQUEST_HEADERS_PARAM)
        if not isinstance(signed_headers_object, Mapping):
            raise TypeError("S3 request signing did not produce request headers")
        signed_headers: Final = _S3_SIGNED_REQUEST_HEADERS_ADAPTER.validate_python(signed_headers_object)
        range_headers: Final = MappingProxyType({**signed_headers, "Range": "bytes=0-0"})
        litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM] = range_headers  # rebind-ok: handed to validate_environment
        litellm_params[S3_RETRIEVE_FILE_ID_PARAM] = file_id  # rebind-ok: required by response transform
        litellm_params[S3_RETRIEVE_FILE_KEY_PARAM] = object_key  # rebind-ok: required by response transform
        litellm_params[S3_RETRIEVE_FILE_RELATIVE_KEY_PARAM] = relative_key  # rebind-ok: required by response transform
        return url, params

    def transform_retrieve_file_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> OpenAIFileObject:
        """Build file metadata, accepting 416 only when S3 proves the object is empty."""
        file_id: Final = litellm_params.get(S3_RETRIEVE_FILE_ID_PARAM)
        object_key: Final = litellm_params.get(S3_RETRIEVE_FILE_KEY_PARAM)
        relative_key: Final = litellm_params.get(S3_RETRIEVE_FILE_RELATIVE_KEY_PARAM)
        if not isinstance(file_id, str) or not isinstance(object_key, str) or not isinstance(relative_key, str):
            raise TypeError("S3 retrieve response is missing request context")

        file_size: Final = _retrieved_s3_file_size(raw_response)

        last_modified: Final = _header_or_empty(raw_response.headers, "Last-Modified")
        created_at: Final = int(parsedate_to_datetime(last_modified).timestamp()) if last_modified else 0
        return OpenAIFileObject(
            id=file_id,
            bytes=file_size,
            created_at=created_at,
            filename=posixpath.basename(object_key),
            object="file",
            purpose="batch_output" if relative_key.startswith(BEDROCK_MANAGED_S3_OUTPUT_PREFIX) else "batch",
            status="processed",
        )

    def transform_delete_file_request(
        self,
        file_id: str,
        optional_params: Mapping[str, object],
        litellm_params: MutableMapping[str, object],
    ) -> tuple[str, dict[str, str]]:
        return self._transform_s3_file_request(
            file_id=file_id, method="DELETE", optional_params=optional_params, litellm_params=litellm_params
        )

    def transform_delete_file_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> FileDeleted:
        if raw_response.status_code != 204:
            raise BedrockError(
                status_code=raw_response.status_code if raw_response.status_code >= 400 else 502,
                message=raw_response.text or f"S3 file deletion returned HTTP {raw_response.status_code}",
                headers=raw_response.headers,
            )
        context: Final = _S3DeleteContext.model_validate(logging_obj.model_call_details.get("additional_args"))
        return FileDeleted(id=context.file_id, deleted=True, object="file")

    def transform_list_files_request(
        self,
        purpose: str | None,
        optional_params: Mapping[str, object],
        litellm_params: MutableMapping[str, object],
    ) -> tuple[str, dict[str, str]]:
        litellm_params[LIST_FILES_PURPOSE_PARAM] = purpose  # rebind-ok: handed to the response transform
        litellm_params[LIST_FILES_LOCATION_PARAM] = purpose  # rebind-ok: names the location the next page walks
        return self._signed_listing_request(purpose, optional_params, litellm_params, continuation_token=None)

    def transform_list_files_next_request(
        self,
        raw_response: httpx.Response,
        optional_params: Mapping[str, object],
        litellm_params: MutableMapping[str, object],
    ) -> tuple[str, dict[str, str]] | None:
        if raw_response.status_code >= 400:
            return None
        continuation_token: Final = ET.fromstring(raw_response.content).findtext("{*}NextContinuationToken")
        if continuation_token:
            return self._signed_listing_request(
                _walked_listing_purpose(litellm_params), optional_params, litellm_params, continuation_token
            )
        if not _output_location_still_unlisted(litellm_params):
            return None
        litellm_params[LIST_FILES_LOCATION_PARAM] = "batch_output"  # rebind-ok: the input location is fully listed
        return self._signed_listing_request("batch_output", optional_params, litellm_params, continuation_token=None)

    def _signed_listing_request(
        self,
        purpose: str | None,
        optional_params: Mapping[str, object],
        litellm_params: MutableMapping[str, object],
        continuation_token: str | None,
    ) -> tuple[str, dict[str, str]]:
        bucket_name, configured_prefix = split_configured_cloud_bucket_name(
            _listing_bucket_name(litellm_params, purpose)
        )
        target: Final = self._s3_request_target(optional_params=optional_params, litellm_params=litellm_params)
        url: Final = f"{target.endpoint_url}/{bucket_name}/"
        listing_query: Final = _listing_query(configured_prefix, purpose)
        continuation_query: Final = (("continuation-token", continuation_token),) if continuation_token else ()
        query: Final[dict[str, str]] = dict(  # mutable-ok: the base files contract returns the query as a dict
            listing_query + continuation_query
        )
        signed_headers: Final = self._sign_s3_request_without_body(
            method="GET",
            api_base=f"{url}?{urlencode(query, quote_via=quote, safe='')}",
            aws_region_name=target.aws_region_name,
            request_params=target.request_params,
            litellm_params=litellm_params,
        )
        litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM] = signed_headers  # rebind-ok: handed to validate_environment
        return url, query

    def transform_list_files_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> list[OpenAIFileObject]:
        if raw_response.status_code >= 400:
            raise BedrockError(
                status_code=raw_response.status_code,
                message=raw_response.text,
                headers=raw_response.headers,
                response=raw_response,
            )
        purpose: Final = _requested_listing_purpose(litellm_params)
        configured_bucket_name: Final = _listing_bucket_name(litellm_params, _walked_listing_purpose(litellm_params))
        allow_legacy_cloud_file_ids: Final = should_allow_legacy_cloud_file_ids(litellm_params)
        listing: Final = ET.fromstring(raw_response.content)
        bucket_name: Final = (
            listing.findtext("{*}Name") or split_configured_cloud_bucket_name(configured_bucket_name)[0]
        )
        listed_files: Final = (
            _listed_managed_file(entry, bucket_name, configured_bucket_name, allow_legacy_cloud_file_ids)
            for entry in listing.iterfind("{*}Contents")
        )
        return [
            listed_file
            for listed_file in listed_files
            if listed_file is not None and (purpose is None or listed_file.purpose == purpose)
        ]

    def transform_file_content_request(
        self,
        file_content_request: FileContentRequest,
        optional_params: Mapping[str, object],
        litellm_params: MutableMapping[str, object],
    ) -> tuple[str, dict[str, str]]:
        """
        Build a SigV4-signed S3 GetObject request for a Bedrock batch file.

        Bedrock batch file ids are `s3://bucket/key` URIs (or unified ids
        that decode to one); the bucket and key are validated against the
        server-configured bucket before any request is signed.
        """
        file_id: Final = file_content_request.get("file_id")
        if not file_id:
            raise ValueError("file_id is required for Bedrock file content retrieval")

        return self._transform_s3_file_request(
            file_id=file_id, method="GET", optional_params=optional_params, litellm_params=litellm_params
        )

    def _transform_s3_file_request(
        self,
        *,
        file_id: str,
        method: Literal["GET", "DELETE"],
        optional_params: Mapping[str, object],
        litellm_params: MutableMapping[str, object],
    ) -> tuple[str, dict[str, str]]:
        bucket_name, object_key = _resolve_managed_s3_object(file_id=file_id, litellm_params=litellm_params)
        target: Final = self._s3_request_target(optional_params=optional_params, litellm_params=litellm_params)
        url: Final = f"{target.endpoint_url}/{bucket_name}/{encode_s3_object_key_for_url(object_key)}"
        signed_headers: Final = self._sign_s3_request_without_body(
            method=method,
            api_base=url,
            aws_region_name=target.aws_region_name,
            request_params=target.request_params,
            litellm_params=litellm_params,
        )
        litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM] = signed_headers  # rebind-ok: handed to validate_environment
        return url, {}

    def _s3_request_target(
        self,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> _S3RequestTarget:
        """
        The shared files handler passes optional_params={}, so AWS credentials and
        region arrive via litellm_params here (unlike the upload path).
        s3_region_name wins over aws_region_name, same priority as get_complete_file_url.
        """
        request_params: Final = _BedrockS3RequestParams.model_validate(
            MappingProxyType({**litellm_params, **optional_params})
        )
        region_preference: Final = request_params.s3_region_name or request_params.aws_region_name
        aws_region_name: Final = self._get_aws_region_name(
            optional_params={"aws_region_name": region_preference},
            model="",
        )
        endpoint_url: Final = (
            request_params.s3_endpoint_url or f"https://s3.{aws_region_name}.{get_aws_dns_suffix(aws_region_name)}"
        ).rstrip("/")
        return _S3RequestTarget(
            endpoint_url=endpoint_url, aws_region_name=aws_region_name, request_params=request_params
        )

    def _sign_s3_request_without_body(
        self,
        method: Literal["GET", "DELETE"],
        api_base: str,
        aws_region_name: str,
        request_params: _BedrockS3RequestParams,
        litellm_params: Mapping[str, object] | None = None,
    ) -> Mapping[str, str]:
        """
        SigV4-sign a bodiless S3 request (GetObject, DeleteObject, ListObjectsV2),
        mirroring `_sign_s3_request` (PUT).
        """
        try:
            import hashlib

            from botocore.auth import S3SigV4Auth
            from botocore.awsrequest import AWSRequest
        except ImportError:
            raise ImportError("Missing boto3 to call bedrock. Run 'pip install boto3'.")

        credentials: Final = self.resolve_s3_credentials(
            {**(litellm_params or {}), **request_params.model_dump(exclude_none=True)}, aws_region_name
        )

        empty_body_hash: Final = hashlib.sha256(b"").hexdigest()
        aws_request: Final = AWSRequest(  # any-ok: botocore AWSRequest is untyped
            method=method,
            url=api_base,
            headers={"x-amz-content-sha256": empty_body_hash},
        )
        auth: Final = S3SigV4Auth(credentials, "s3", aws_region_name)  # any-ok: botocore untyped
        auth.add_auth(aws_request)  # any-ok: botocore request mutation is untyped
        return MappingProxyType(dict(aws_request.headers))  # any-ok: botocore headers are untyped

    def transform_file_content_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> HttpxBinaryResponseContent:
        if raw_response.status_code >= 400:
            raise BedrockError(
                status_code=raw_response.status_code,
                message=raw_response.text,
                headers=raw_response.headers,
                response=raw_response,
            )
        return HttpxBinaryResponseContent(response=raw_response, batch_input_format=BatchInputFormat.BEDROCK)


class BedrockJsonlFilesTransformation:
    """
    Transforms OpenAI /v1/files/* requests to Bedrock S3 file uploads for batch processing
    """

    def _get_content_from_openai_file(self, openai_file_content: FileTypes) -> str:
        """
        Helper to extract content from various OpenAI file types and return as string.

        Handles:
        - Direct content (str, bytes, IO[bytes])
        - Tuple formats: (filename, content, [content_type], [headers])
        - PathLike objects
        """
        content: str | bytes = b""
        # Extract file content from tuple if necessary
        if isinstance(openai_file_content, tuple):
            # Take the second element which is always the file content
            file_content = openai_file_content[1]
        else:
            file_content = openai_file_content

        # Handle different file content types
        if isinstance(file_content, str):
            # String content can be used directly
            content = file_content
        elif isinstance(file_content, bytes):
            # Bytes content can be decoded
            content = file_content
        elif isinstance(file_content, PathLike):  # PathLike
            with open(str(file_content), "rb") as f:
                content = f.read()
        elif hasattr(file_content, "read"):  # IO[bytes]
            # File-like objects need to be read
            content = file_content.read()

        return _decode_batch_input(content)
