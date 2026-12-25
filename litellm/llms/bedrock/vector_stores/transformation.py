import base64
import hashlib
import re
from collections.abc import Awaitable, Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain, product
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol, cast, runtime_checkable
from urllib.parse import quote, urlparse

import httpx
from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.aws_partition import get_aws_dns_suffix
from litellm.litellm_core_utils.cloud_storage_security import s3_object_location
from litellm.litellm_core_utils.core_helpers import decoded_json_object, drops_unsupported_params, keyword_arguments
from litellm.litellm_core_utils.optional_imports import ensure_optional_import
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, join_api_base
from litellm.llms.base_llm.vector_store.transformation import BaseVectorStoreConfig
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, run_off_loop_if_aws
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.types.integrations.rag.bedrock_knowledgebase import (
    BedrockKBContent,
    BedrockKBImageFormat,
    BedrockKBLocation,
    BedrockKBResponse,
    BedrockKBRetrievalConfiguration,
    BedrockKBRetrievalQuery,
    BedrockKBUserContext,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.vector_stores import (
    RETRIEVAL_QUERY_PARAMS,
    VECTOR_STORE_OPENAI_PARAMS,
    BaseVectorStoreAuthCredentials,
    OpenAIComparisonFilter,
    OpenAICompoundFilter,
    OpenAIEqualityFilter,
    OpenAIMembershipFilter,
    OpenAIRangeFilter,
    OpenAIVectorStoreFilter,
    VectorStoreCreateOptionalRequestParams,
    VectorStoreCreateResponse,
    VectorStoreIndexEndpoints,
    VectorStoreResultContent,
    VectorStoreSearchImageMediaType,
    VectorStoreSearchOptionalRequestParams,
    VectorStoreSearchQueryImage,
    VectorStoreSearchQueryImageInput,
    VectorStoreSearchQueryImageURL,
    VectorStoreSearchResponse,
    VectorStoreSearchResult,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_AWS_COMPARISON_OPERATORS: Final = MappingProxyType(
    {
        "eq": "equals",
        "ne": "notEquals",
        "gt": "greaterThan",
        "gte": "greaterThanOrEquals",
        "lt": "lessThan",
        "lte": "lessThanOrEquals",
        "in": "in",
        "nin": "notIn",
    }
)
_AWS_LOGICAL_OPERATORS: Final = MappingProxyType({"and": "andAll", "or": "orAll"})
_NUMERIC_MEMBERSHIP: Final = MappingProxyType({"in": ("or", "eq"), "nin": ("and", "ne")})
_AWS_FILTER_KEYS: Final = frozenset(
    (
        *_AWS_COMPARISON_OPERATORS.values(),
        *_AWS_LOGICAL_OPERATORS.values(),
        "startsWith",
        "listContains",
        "stringContains",
    )
)
_OPENAI_FILTER: Final[TypeAdapter[OpenAIComparisonFilter | OpenAICompoundFilter]] = TypeAdapter(OpenAIVectorStoreFilter)
_MAX_REASON_CHARS: Final = 2000
_REASON_END_CHARS: Final = _MAX_REASON_CHARS // 2


def _aws_retrieval_filter(openai_filter: OpenAIComparisonFilter | OpenAICompoundFilter) -> Mapping[str, object]:
    match openai_filter:
        case OpenAICompoundFilter():
            return _aws_logical_filter(openai_filter.type, openai_filter.filters)
        case OpenAIMembershipFilter() if _expands_to_logical_filter(openai_filter):
            return _aws_logical_filter(_NUMERIC_MEMBERSHIP[openai_filter.type][0], (openai_filter,))
        case OpenAIMembershipFilter():
            return _aws_comparison(openai_filter.type, openai_filter.key, list(openai_filter.value))
        case OpenAIEqualityFilter() | OpenAIRangeFilter():
            return _aws_comparison(openai_filter.type, openai_filter.key, openai_filter.value)


def _aws_logical_filter(
    operator: str, members: tuple[OpenAIComparisonFilter | OpenAICompoundFilter, ...]
) -> Mapping[str, object]:
    aws_members: Final = tuple(chain.from_iterable(_aws_group_members(operator, member) for member in members))
    if len(aws_members) == 1:
        return aws_members[0]
    return {_AWS_LOGICAL_OPERATORS[operator]: list(aws_members)}


def _aws_group_members(
    operator: str, member: OpenAIComparisonFilter | OpenAICompoundFilter
) -> tuple[Mapping[str, object], ...]:
    match member:
        case OpenAICompoundFilter() if member.type == operator:
            return tuple(chain.from_iterable(_aws_group_members(operator, nested) for nested in member.filters))
        case OpenAIMembershipFilter() if (
            _expands_to_logical_filter(member) and _NUMERIC_MEMBERSHIP[member.type][0] == operator
        ):
            return tuple(
                _aws_comparison(_NUMERIC_MEMBERSHIP[member.type][1], member.key, item) for item in member.value
            )
        case _:
            return (_aws_retrieval_filter(member),)


def _expands_to_logical_filter(membership: OpenAIMembershipFilter) -> bool:
    return not all(isinstance(item, str) for item in membership.value)


def _aws_comparison(operator: str, key: str, value: str | float | list[str | float]) -> Mapping[str, object]:
    return {_AWS_COMPARISON_OPERATORS[operator]: {"key": key, "value": value}}


def _validation_reason(error: ValidationError) -> str:
    reason: Final = "; ".join(
        ".".join(("filters", *(str(part) for part in detail["loc"]))) + f": {detail['msg']}"
        for detail in error.errors()
    )
    return (
        reason if len(reason) <= _MAX_REASON_CHARS else f"{reason[:_REASON_END_CHARS]}...{reason[-_REASON_END_CHARS:]}"
    )


@runtime_checkable
class _SupportsSetDefault(Protocol):
    def setdefault(self, key: str, default: object, /) -> object: ...


@runtime_checkable
class _SupportsSetItem(Protocol):
    def __setitem__(self, key: str, value: object, /) -> None: ...


def _setdefault_target(value: object) -> _SupportsSetDefault:
    if isinstance(value, _SupportsSetDefault):
        return value
    raise AttributeError(f"{type(value).__name__!r} object has no attribute 'setdefault'", name="setdefault", obj=value)


def _item_assignment_target(value: object) -> _SupportsSetItem:
    if isinstance(value, _SupportsSetItem):
        return value
    raise TypeError(f"'{type(value).__name__}' object does not support item assignment")


def _vector_search_configuration(retrieval_config: object) -> Mapping[str, object]:
    return decoded_json_object(decoded_json_object(retrieval_config).get("vectorSearchConfiguration", {}))


_DECODED_JSON: Final = TypeAdapter(object)


class _KBResponseFields(TypedDict, total=False, extra_items=object):
    pass


_BEDROCK_IMAGE_FORMATS: Final[Mapping[VectorStoreSearchImageMediaType, BedrockKBImageFormat]] = MappingProxyType(
    {"image/jpeg": "jpeg", "image/png": "png", "image/gif": "gif", "image/webp": "webp"}
)
_BASE64_DATA_URI: Final = re.compile(r"data:(?P<media_type>[^;,]*)[^,]*;base64,(?P<data>.*)", re.DOTALL)
_SOURCE_FILE_MIME_TYPE_KEY: Final = "x-amz-bedrock-kb-source-file-mime-type"
_UNKNOWN_MEDIA_TYPE: Final = "application/octet-stream"
_RETRIEVAL_QUERY_UNSUPPORTED: Final = (
    "bedrock vector stores do not take retrievalQuery. Send query, or query_image to search by image. To drop it, "
    "set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n"
)


_QUERY_IMAGE_MAX_BYTES: Final = 5 * 1024 * 1024
_EMPTY_BODY_SHA256: Final = hashlib.sha256(b"").hexdigest()
_RANGE_NOT_SATISFIABLE: Final = 416
_S3_ERROR_FIELDS: Final = (re.compile(r"<Code>([^<]*)</Code>"), re.compile(r"<Message>([^<]*)</Message>"))
_CONTENT_RANGE_TOTAL: Final = re.compile(r"bytes \d+-\d+/(\d+)")
_SNIFFED_IMAGE_MEDIA_TYPES: Final[Mapping[str, VectorStoreSearchImageMediaType]] = MappingProxyType(
    {"png": "image/png", "jpeg": "image/jpeg", "gif": "image/gif", "webp": "image/webp"}
)


class _QueryImageParams(TypedDict, total=False):
    query_image: ReadOnly[VectorStoreSearchQueryImageInput | None]


@dataclass(frozen=True, slots=True)
class _S3ImageRead:
    uri: str
    region: str
    url: str
    headers: Mapping[str, str]


def _query_image_error(message: str) -> BadRequestError:
    return BadRequestError(message=message, model="", llm_provider="bedrock")


def _s3_error(response: httpx.Response) -> str:
    matches: Final = (pattern.search(response.text) for pattern in _S3_ERROR_FIELDS)
    fields: Final = tuple(match.group(1) for match in matches if match is not None)
    return ": ".join(fields) or f"HTTP {response.status_code}"


def _s3_object_size(response: httpx.Response) -> int:
    total: Final = _CONTENT_RANGE_TOTAL.fullmatch(next(iter(response.headers.get_list("content-range")), ""))
    return len(response.content) if total is None else int(total.group(1))


def _s3_query_image(read: _S3ImageRead, response: httpx.Response) -> VectorStoreSearchQueryImage:
    from litellm.litellm_core_utils.token_counter import get_image_type

    if response.status_code == _RANGE_NOT_SATISFIABLE:
        raise _query_image_error(f"query_image {read.uri} is an empty S3 object")
    if response.status_code >= 300:
        bucket_region: Final = next(iter(response.headers.get_list("x-amz-bucket-region")), read.region)
        elsewhere: Final = (
            "" if bucket_region == read.region else f". The bucket is in {bucket_region}, not the store's {read.region}"
        )
        raise BedrockError(
            status_code=max(response.status_code, 400),
            message=f"Could not read query_image {read.uri} from S3: {_s3_error(response).rstrip('.')}{elsewhere}",
            headers=response.headers,
        )
    size: Final = _s3_object_size(response)
    if size > _QUERY_IMAGE_MAX_BYTES:
        raise _query_image_error(
            f"query_image {read.uri} is {size} bytes, over the {_QUERY_IMAGE_MAX_BYTES} byte limit "
            "Bedrock sets on an image query"
        )
    media_type: Final = _SNIFFED_IMAGE_MEDIA_TYPES.get(get_image_type(response.content) or "")
    if media_type is None:
        raise _query_image_error(f"query_image {read.uri} is not a PNG, JPEG, GIF, or WebP image")
    return VectorStoreSearchQueryImage(
        type="base64", media_type=media_type, data=base64.b64encode(response.content).decode()
    )


def _s3_query_image_source(params: _QueryImageParams) -> VectorStoreSearchQueryImageURL | None:
    query_image: Final = params.get("query_image")
    return None if query_image is None or query_image["type"] == "base64" else query_image


def _retrieval_query(query: str, params: _QueryImageParams) -> BedrockKBRetrievalQuery:
    query_image: Final = params.get("query_image")
    if query_image is None:
        return BedrockKBRetrievalQuery(text=query)
    if query_image["type"] == "url":
        raise _query_image_error(f"query_image {query_image['url']} was not read from S3 before the search")
    return BedrockKBRetrievalQuery(
        type="IMAGE",
        image={"format": _BEDROCK_IMAGE_FORMATS[query_image["media_type"]], "inlineContent": query_image["data"]},
    )


def _image_content(byte_content: str, metadata: Mapping[str, object]) -> VectorStoreResultContent:
    data_uri: Final = _BASE64_DATA_URI.fullmatch(byte_content)
    declared_media_type: Final = data_uri.group("media_type") if data_uri is not None else ""
    source_file_media_type: Final = metadata.get(_SOURCE_FILE_MIME_TYPE_KEY)
    return VectorStoreResultContent(
        type="image",
        source={
            "type": "base64",
            "media_type": (
                source_file_media_type
                if isinstance(source_file_media_type, str) and source_file_media_type.startswith("image/")
                else declared_media_type or _UNKNOWN_MEDIA_TYPE
            ),
            "data": data_uri.group("data") if data_uri is not None else byte_content,
        },
    )


def _result_content(
    content: BedrockKBContent | None, metadata: Mapping[str, object], include_images: bool
) -> VectorStoreResultContent | None:
    if content is None:
        return None
    text: Final = content.get("text")
    if text is not None:
        return VectorStoreResultContent(text=text, type="text")
    byte_content: Final = content.get("byteContent")
    if not include_images or content.get("type") != "IMAGE" or not byte_content:
        return None
    return _image_content(byte_content, metadata)


def _filename_from_uri(uri: str) -> str:
    try:
        parsed_uri: Final = urlparse(uri)
    except ValueError:
        return uri
    return parsed_uri.path.split("/")[-1] or parsed_uri.netloc


def _filename_from_location_uri(uri: str) -> str:
    if uri.startswith("s3://"):
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        return key.rstrip("/").split("/")[-1] or bucket
    try:
        parsed_uri: Final = urlparse(uri)
    except ValueError:
        return uri
    return parsed_uri.path.rstrip("/").split("/")[-1] or parsed_uri.netloc


def _document_from_location(location: BedrockKBLocation) -> tuple[str, str] | None:
    custom_document_id: Final = (location.get("customDocumentLocation") or {}).get("id")
    if custom_document_id:
        return custom_document_id, custom_document_id
    location_uris: Final = (
        (location.get("s3Location") or {}).get("uri"),
        (location.get("webLocation") or {}).get("url"),
        (location.get("kendraDocumentLocation") or {}).get("uri"),
    )
    document_uri: Final = next((uri for uri in location_uris if uri), None)
    if document_uri is None:
        return None
    filename: Final = _filename_from_location_uri(document_uri)
    return (document_uri, filename) if filename else None


class BedrockVectorStoreConfig(BaseVectorStoreConfig, BaseAWSLLM):
    """Vector store configuration for AWS Bedrock Knowledge Bases."""

    def __init__(self) -> None:
        BaseVectorStoreConfig.__init__(self)
        BaseAWSLLM.__init__(self)

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: base passes response headers as a dict
    ) -> BedrockError:
        return BedrockError(status_code=status_code, message=error_message, headers=headers)

    def get_auth_credentials(self, litellm_params: Mapping[str, object]) -> BaseVectorStoreAuthCredentials:
        return {}

    def get_vector_store_endpoints_by_type(self) -> VectorStoreIndexEndpoints:
        return {
            "read": [("POST", "/knowledgebases/{knowledge_base_id}/retrieve")],
            "write": [],
        }

    def get_supported_openai_params(self, model: str) -> list[VECTOR_STORE_OPENAI_PARAMS]:
        return ["filters", "max_num_results", "ranking_options", "query_image"]

    def _s3_image_read(
        self, query_image: VectorStoreSearchQueryImageURL, litellm_params: Mapping[str, object]
    ) -> _S3ImageRead:
        location: Final = s3_object_location(query_image["url"])
        if location is None:
            raise _query_image_error(f"query_image.url {query_image['url']} is not an s3://<bucket>/<key> URL")
        region_param: Final = litellm_params.get("aws_region_name")
        region: Final[str] = self.get_aws_region_name_for_non_llm_api_calls(
            aws_region_name=region_param if isinstance(region_param, str) else None
        )
        url: Final = (
            f"https://s3.{region}.{get_aws_dns_suffix(region)}/{location.bucket}/{quote(location.key, safe='/~')}"
        )
        ensure_optional_import("botocore")
        from botocore.auth import S3SigV4Auth
        from botocore.awsrequest import AWSRequest

        request: Final = AWSRequest(  # any-ok: botocore AWSRequest is untyped
            method="GET",
            url=url,
            headers={"x-amz-content-sha256": _EMPTY_BODY_SHA256, "Range": f"bytes=0-{_QUERY_IMAGE_MAX_BYTES}"},
        )
        S3SigV4Auth(self.resolve_s3_credentials(litellm_params, region), "s3", region).add_auth(request)
        return _S3ImageRead(
            uri=query_image["url"], region=region, url=url, headers=MappingProxyType(dict(request.headers))
        )

    def resolve_search_params(
        self,
        vector_store_id: str,
        vector_store_search_optional_params: VectorStoreSearchOptionalRequestParams,
        api_base: str,
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
        get: Callable[[str, Mapping[str, object]], httpx.Response],
    ) -> VectorStoreSearchOptionalRequestParams:
        query_image: Final = _s3_query_image_source(vector_store_search_optional_params)
        if query_image is None:
            return vector_store_search_optional_params
        read: Final = self._s3_image_read(query_image, litellm_params)
        return {
            **vector_store_search_optional_params,
            "query_image": _s3_query_image(read, get(read.url, read.headers)),
        }

    async def aresolve_search_params(
        self,
        vector_store_id: str,
        vector_store_search_optional_params: VectorStoreSearchOptionalRequestParams,
        api_base: str,
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
        get: Callable[[str, Mapping[str, object]], Awaitable[httpx.Response]],
    ) -> VectorStoreSearchOptionalRequestParams:
        query_image: Final = _s3_query_image_source(vector_store_search_optional_params)
        if query_image is None:
            return vector_store_search_optional_params
        read: Final = await run_off_loop_if_aws(self, self._s3_image_read, query_image, litellm_params)
        return {
            **vector_store_search_optional_params,
            "query_image": _s3_query_image(read, await get(read.url, read.headers)),
        }

    def _map_operator_to_aws(self, operator: str) -> str:
        return _AWS_COMPARISON_OPERATORS.get(operator, operator)

    def _map_operator_filter(self, filter_dict: dict) -> dict[str, object]:
        """
        Map a single OpenAI operator filter to AWS KB format.

        OpenAI format: {"key": <key>, "value": <value>, "operator": <operator>}
        AWS KB format: {"operator": {"key": <key>, "value": <value>}}
        """
        aws_operator: Final = self._map_operator_to_aws(filter_dict["operator"])
        return {
            aws_operator: {
                "key": filter_dict["key"],
                "value": filter_dict["value"],
            }
        }

    def _map_and_or_filters(self, value: dict) -> dict[str, object]:
        """
        Map OpenAI and/or filters to AWS KB format.

        OpenAI format: {"and" | "or": [{"key": <key>, "value": <value>, "operator": <operator>}]}
        AWS KB format: {"andAll" | "orAll": [{"operator": {"key": <key>, "value": <value>}}]}

        Note: AWS requires andAll/orAll to have at least 2 elements.
        For single filters, unwrap and return just the operator.
        """
        aws_filters: Final[dict[str, object]] = {}

        if "and" in value:
            and_filters: Final = value["and"]
            # If only 1 filter, return just the operator (AWS requires andAll to have >=2 elements)
            if len(and_filters) == 1:
                return self._map_operator_filter(and_filters[0])

            aws_filters["andAll"] = [
                {
                    self._map_operator_to_aws(and_filters[i]["operator"]): {
                        "key": and_filters[i]["key"],
                        "value": and_filters[i]["value"],
                    }
                }
                for i in range(len(and_filters))
            ]

        if "or" in value:
            or_filters: Final = value["or"]
            # If only 1 filter, return just the operator (AWS requires orAll to have >=2 elements)
            if len(or_filters) == 1:
                return self._map_operator_filter(or_filters[0])

            aws_filters["orAll"] = [
                {
                    self._map_operator_to_aws(or_filters[i]["operator"]): {
                        "key": or_filters[i]["key"],
                        "value": or_filters[i]["value"],
                    }
                }
                for i in range(len(or_filters))
            ]

        return aws_filters

    def combine_search_filters(self, registered: object, requested: object) -> object:
        if registered is None or requested is None or registered == requested:
            return super().combine_search_filters(registered, requested)
        return {
            "andAll": [
                self._aws_filters(registered, drop_params=False),
                self._aws_filters(requested, drop_params=False),
            ]
        }

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        drop_params: bool,
    ) -> dict[str, object]:
        for param, value in non_default_params.items():
            if param == "max_num_results":
                optional_params["numberOfResults"] = value
            elif param == "filters" and value is not None:
                optional_params["filters"] = self._aws_filters(value, drop_params=drop_params)

        return optional_params

    def _aws_filters(self, filters: object, drop_params: bool) -> Mapping[str, object] | None:
        if not isinstance(filters, dict):
            return self._invalid_filters(f"filters must be an object, got {type(filters).__name__}", drop_params)
        if not filters:
            return self._invalid_filters("filters must not be empty", drop_params)
        if "operator" in filters:
            return self._map_operator_filter(filters)
        if "and" in filters or "or" in filters:
            return self._map_and_or_filters(filters)
        if "type" in filters and filters.keys().isdisjoint(_AWS_FILTER_KEYS):
            try:
                return _aws_retrieval_filter(_OPENAI_FILTER.validate_python(filters))
            except ValidationError as error:
                return self._invalid_filters(_validation_reason(error), drop_params)
        return filters

    @staticmethod
    def _invalid_filters(reason: str, drop_params: bool) -> None:
        if not drop_params:
            raise BadRequestError(
                message=f"Invalid filters for the Bedrock vector store: {reason}. "
                "Fix the filter, or set drop_params to drop it.",
                model=None,
                llm_provider="bedrock",
            ) from None
        verbose_logger.debug("Dropping invalid Bedrock vector store filters under drop_params: %s", reason)

    def validate_environment(
        self, headers: dict[str, object], litellm_params: GenericLiteLLMParams | None
    ) -> dict[str, object]:
        headers = headers or {}
        headers.setdefault("Content-Type", "application/json")
        return headers

    def get_complete_url(self, api_base: str | None, litellm_params: dict) -> str:
        aws_region_name: Final = litellm_params.get("aws_region_name")
        endpoint_url, _ = self.get_runtime_endpoint(
            api_base=api_base,
            aws_bedrock_runtime_endpoint=litellm_params.get("aws_bedrock_runtime_endpoint"),
            aws_region_name=self.get_aws_region_name_for_non_llm_api_calls(aws_region_name=aws_region_name),
            endpoint_type="agent",
        )
        return join_api_base(endpoint_url, "knowledgebases")

    def transform_search_vector_store_request(
        self,
        vector_store_id: str,
        query: str | list[str],
        vector_store_search_optional_params: VectorStoreSearchOptionalRequestParams,
        api_base: str,
        litellm_logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
        extra_body: dict[str, object] | None = None,
    ) -> tuple[str, dict[str, object]]:
        if isinstance(query, list):
            query = " ".join(query)

        encoded_vector_store_id: Final = encode_url_path_segment(vector_store_id, field_name="vector_store_id")
        url: Final = join_api_base(api_base, f"{encoded_vector_store_id}/retrieve")

        caller_params: Final = decoded_json_object(litellm_params)
        caller_sources: Final = self._caller_sources(extra_body=extra_body, litellm_params=caller_params)
        if self._caller_value(caller_sources, RETRIEVAL_QUERY_PARAMS) is not None and not drops_unsupported_params(
            caller_params.get("drop_params")
        ):
            raise BadRequestError(message=_RETRIEVAL_QUERY_UNSUPPORTED, model="", llm_provider="bedrock")
        request_body: Final[dict[str, object]] = {
            "retrievalQuery": _retrieval_query(query, vector_store_search_optional_params),
        }

        retrieval_config: Final[object] = (
            deepcopy(extra_body.get("retrievalConfiguration") or extra_body.get("retrieval_configuration") or {})
            if isinstance(extra_body, dict)
            else {}
        )
        max_results: Final = vector_store_search_optional_params.get("max_num_results")
        if max_results is not None:
            existing_number_of_results: Final = _vector_search_configuration(retrieval_config).get("numberOfResults")
            if existing_number_of_results is not None and existing_number_of_results != max_results:
                verbose_logger.debug(
                    "Overriding extra_body retrievalConfiguration.vectorSearchConfiguration.numberOfResults (%s) with max_num_results=%s",
                    existing_number_of_results,
                    max_results,
                )
            _item_assignment_target(_setdefault_target(retrieval_config).setdefault("vectorSearchConfiguration", {}))[
                "numberOfResults"
            ] = max_results
        filters: Final = vector_store_search_optional_params.get("filters")
        if filters is not None:
            existing_filter: Final = _vector_search_configuration(retrieval_config).get("filter")
            if existing_filter is not None and existing_filter != filters:
                verbose_logger.debug(
                    "Overriding extra_body retrievalConfiguration.vectorSearchConfiguration.filter with filters from vector_store_search_optional_params"
                )
            _item_assignment_target(_setdefault_target(retrieval_config).setdefault("vectorSearchConfiguration", {}))[
                "filter"
            ] = filters
        if retrieval_config:
            request_body["retrievalConfiguration"] = cast(BedrockKBRetrievalConfiguration, retrieval_config)
        user_context: Final = self._user_context(caller_sources)
        if user_context is not None:
            request_body["userContext"] = user_context

        litellm_logging_obj.model_call_details["query"] = query
        return url, request_body

    @staticmethod
    def _caller_sources(
        extra_body: Mapping[str, object] | None, litellm_params: Mapping[str, object]
    ) -> tuple[Mapping[str, object], ...]:
        return tuple(source for source in (extra_body, litellm_params) if isinstance(source, Mapping))

    @staticmethod
    def _caller_value(sources: tuple[Mapping[str, object], ...], keys: tuple[str, ...]) -> object:
        return next((source[key] for source, key in product(sources, keys) if source.get(key) is not None), None)

    @staticmethod
    def _user_context(sources: tuple[Mapping[str, object], ...]) -> BedrockKBUserContext | None:
        found: Final = BedrockVectorStoreConfig._caller_value(sources, ("userContext", "user_context"))
        return None if found is None else cast(BedrockKBUserContext, found)

    def sign_request(
        self,
        headers: dict[str, object],
        optional_params: dict[str, object],
        request_data: dict[str, object],
        api_base: str,
        api_key: str | None = None,
    ) -> tuple[dict[str, object], bytes | None]:
        return self._sign_request(
            service_name="bedrock",
            headers=headers,
            optional_params=optional_params,
            request_data=request_data,
            api_base=api_base,
            api_key=api_key,
        )

    def _get_source_document(
        self, metadata: Mapping[str, object], location: BedrockKBLocation | None
    ) -> tuple[str, str]:
        metadata_uri: Final = metadata.get("x-amz-bedrock-kb-source-uri")
        if isinstance(metadata_uri, str) and metadata_uri:
            return metadata_uri, _filename_from_uri(metadata_uri)
        location_document: Final = _document_from_location(location) if location else None
        if location_document:
            return location_document
        chunk_id: Final = metadata.get("x-amz-bedrock-kb-chunk-id", "unknown")
        data_source_id: Final = metadata.get("x-amz-bedrock-kb-data-source-id", "unknown")
        return f"bedrock-kb-{chunk_id}", f"bedrock-kb-document-{data_source_id}"

    def _get_attributes_from_metadata(self, metadata: dict[str, object]) -> dict[str, object]:
        """
        Extract all attributes from Bedrock KB metadata.
        Returns a copy of the metadata dictionary.
        """
        if not metadata:
            return {}
        return dict(metadata)

    def transform_search_vector_store_response(
        self, response: httpx.Response, litellm_logging_obj: LiteLLMLoggingObj
    ) -> VectorStoreSearchResponse:
        try:
            response_data: Final = BedrockKBResponse(
                **_KBResponseFields(
                    **keyword_arguments(_DECODED_JSON.validate_python(response.json()), BedrockKBResponse)
                )
            )
            include_images: Final = litellm_logging_obj.model_call_details.get("query_image") is not None
            results: Final[list[VectorStoreSearchResult]] = []
            for item in response_data.get("retrievalResults", []) or []:
                metadata = item.get("metadata", {}) or {}
                result_content = _result_content(item.get("content"), metadata, include_images)
                if result_content is None:
                    continue

                file_id, filename = self._get_source_document(metadata, item.get("location"))
                attributes = self._get_attributes_from_metadata(metadata)

                results.append(
                    VectorStoreSearchResult(
                        score=item.get("score"),
                        content=[result_content],
                        file_id=file_id,
                        filename=filename,
                        attributes=attributes,
                    )
                )
            return VectorStoreSearchResponse(
                object="vector_store.search_results.page",
                search_query=litellm_logging_obj.model_call_details.get("query", ""),
                data=results,
            )
        except Exception as e:
            raise self.get_error_class(
                error_message=str(e),
                status_code=response.status_code,
                headers=response.headers,
            )

    # Vector store creation is not yet implemented
    def transform_create_vector_store_request(
        self,
        vector_store_create_optional_params: VectorStoreCreateOptionalRequestParams,
        api_base: str,
    ) -> tuple[str, dict[str, object]]:
        raise NotImplementedError

    def transform_create_vector_store_response(self, response: httpx.Response) -> VectorStoreCreateResponse:
        raise NotImplementedError
