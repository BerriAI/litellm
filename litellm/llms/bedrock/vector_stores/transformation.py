import re
import time
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from itertools import chain, product
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol, cast, runtime_checkable
from urllib.parse import urlparse

import httpx
from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    decoded_json_object,
    drops_unsupported_params,
    keyword_arguments,
)
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.vector_store.transformation import BaseVectorStoreConfig, SearchAgain
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.types.integrations.rag.bedrock_knowledgebase import (
    BedrockKBContent,
    BedrockKBImageFormat,
    BedrockKBLocation,
    BedrockKBResponse,
    BedrockKBRetrievalConfiguration,
    BedrockKBRetrievalQuery,
    BedrockKBRetrievalResult,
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


_MODALITY_KEY: Final = "x-amz-bedrock-kb-source-file-modality"


def _kb_response(response: httpx.Response) -> BedrockKBResponse:
    return BedrockKBResponse(
        **_KBResponseFields(**keyword_arguments(_DECODED_JSON.validate_python(response.json()), BedrockKBResponse))
    )


def _sent_body(response: httpx.Response) -> Mapping[str, object] | None:
    try:
        return decoded_json_object(_DECODED_JSON.validate_json(response.request.content))
    except (RuntimeError, TypeError, ValueError, AttributeError):
        return None


def _whole_count(value: object) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _modality(hit: BedrockKBRetrievalResult) -> object:
    return (hit.get("metadata") or {}).get(_MODALITY_KEY)


def _is_text_hit(hit: BedrockKBRetrievalResult) -> bool:
    return _result_content(hit.get("content"), hit.get("metadata") or {}, False) is not None


def _dropped_modalities(hits: tuple[BedrockKBRetrievalResult, ...]) -> frozenset[str] | None:
    kept: Final = frozenset(_modality(hit) for hit in hits if _is_text_hit(hit))
    dropped: Final = frozenset(_modality(hit) for hit in hits if not _is_text_hit(hit))
    named_dropped: Final = frozenset(modality for modality in dropped if isinstance(modality, str))
    if not dropped or named_dropped != dropped or "TEXT" in named_dropped:
        return None
    if not all(isinstance(modality, str) for modality in kept) or kept & named_dropped:
        return None
    return named_dropped


_FILLED_STORES: Final[dict[str, frozenset[str]]] = {}  # mutable-ok: per-process memory of dropped modalities
_PROBES: Final[dict[str, tuple[float, frozenset[str]]]] = {}  # mutable-ok: this process's last follow-up per store
_PROBE_AGAIN_AFTER_SECONDS: Final = 10


def _store(url: str | httpx.URL) -> str:
    return str(httpx.URL(url))


def _may_follow_up(store: str, dropped: frozenset[str]) -> bool:
    if dropped <= _FILLED_STORES.get(store, frozenset()):
        return False
    probe: Final = _PROBES.get(store)
    return probe is None or time.monotonic() - probe[0] > _PROBE_AGAIN_AFTER_SECONDS


def _learn(store: str, probe: tuple[float, frozenset[str]]) -> None:
    _FILLED_STORES[store] = _FILLED_STORES.get(store, frozenset()) | probe[1]
    if _PROBES.get(store) is probe:
        _PROBES.pop(store, None)


def _members(aws_filter: object, operator: str) -> Sequence[object] | None:
    mapping: Final = as_str_mapping(aws_filter)
    return None if mapping is None else as_object_list(mapping.get(operator))


def _is_logical(aws_filter: object) -> bool:
    return _members(aws_filter, "andAll") is not None or _members(aws_filter, "orAll") is not None


def _excluding(disjunct: object, exclusion: Mapping[str, object]) -> Mapping[str, object] | None:
    conjuncts: Final = _members(disjunct, "andAll")
    if conjuncts is not None:
        return None if any(_is_logical(member) for member in conjuncts) else {"andAll": [*conjuncts, exclusion]}
    return None if _is_logical(disjunct) else {"andAll": [disjunct, exclusion]}


def _logical_members(aws_filter: object) -> Sequence[object] | None:
    conjuncts: Final = _members(aws_filter, "andAll")
    return conjuncts if conjuncts is not None else _members(aws_filter, "orAll")


def _is_flat_group(members: Sequence[object] | None) -> bool:
    return members is not None and len(members) >= 2 and not any(_is_logical(member) for member in members)


def _bedrock_accepts(aws_filter: object) -> bool:
    members: Final = _logical_members(aws_filter)
    if members is None:
        return True
    nested: Final = tuple(_logical_members(member) for member in members)
    return len(members) >= 2 and all(group is None or _is_flat_group(group) for group in nested)


def _flattened(disjuncts: Sequence[object]) -> Iterator[object]:
    for disjunct in disjuncts:
        yield from _members(disjunct, "orAll") or (disjunct,)


def _exclusion(modalities: frozenset[str]) -> Mapping[str, object]:
    # bounded-ok: a Bedrock metadata filter, not SQL, listing at most the three non-text modalities
    return {"notIn": {"key": _MODALITY_KEY, "value": sorted(modalities)}}


def _without_modalities(sent_filter: object, modalities: frozenset[str]) -> Mapping[str, object] | None:
    exclusion: Final = _exclusion(modalities)
    if sent_filter is None:
        return exclusion
    if not _bedrock_accepts(sent_filter):
        return None
    conjuncts: Final = _members(sent_filter, "andAll")
    if conjuncts is not None:
        return {"andAll": list(conjuncts) if exclusion in conjuncts else [*conjuncts, exclusion]}
    disjuncts: Final = _members(sent_filter, "orAll")
    if disjuncts is None or not any(_is_logical(member) for member in disjuncts):
        return {"andAll": [sent_filter, exclusion]}
    distributed: Final = tuple(_excluding(member, exclusion) for member in _flattened(disjuncts))
    return None if None in distributed else {"orAll": list(distributed)}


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


class _QueryImageParams(TypedDict, total=False):
    query_image: ReadOnly[VectorStoreSearchQueryImage | None]


class _CallerFilterOnlyParams(VectorStoreSearchOptionalRequestParams, total=False):
    caller_filter_only: ReadOnly[bool]


def _is_modality_exclusion(condition: object) -> bool:
    excluded: Final = as_str_mapping((as_str_mapping(condition) or {}).get("notIn")) or {}
    return excluded.get("key") == _MODALITY_KEY


def _excludes_a_modality(aws_filter: object) -> bool:
    members: Final = tuple(_logical_members(aws_filter) or ())
    nested: Final = chain.from_iterable(_logical_members(member) or () for member in members)
    return any(_is_modality_exclusion(condition) for condition in (aws_filter, *members, *nested))


def _sent_remembered_exclusion(rejection: httpx.Response) -> bool:
    sent_body: Final = _sent_body(rejection)
    if sent_body is None or _store(rejection.request.url) not in _FILLED_STORES:
        return False
    sent_filter: Final = _vector_search_configuration(sent_body.get("retrievalConfiguration", {})).get("filter")
    return _excludes_a_modality(sent_filter)


def _first_call_filter(url: str, params: _QueryImageParams, retrieval_config: object) -> Mapping[str, object] | None:
    modalities: Final = _FILLED_STORES.get(_store(url))
    search: Final = _vector_search_configuration(retrieval_config)
    if modalities is None or "rerankingConfiguration" in search or "caller_filter_only" in params:
        return None
    if "query_image" in params and params["query_image"] is not None:
        return None
    return _without_modalities(search.get("filter"), modalities)


def _retrieval_query(query: str, params: _QueryImageParams) -> BedrockKBRetrievalQuery:
    query_image: Final = params.get("query_image")
    if query_image is None:
        return BedrockKBRetrievalQuery(text=query)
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
        first_call_filter: Final = _first_call_filter(url, vector_store_search_optional_params, retrieval_config)
        if first_call_filter is not None:
            _item_assignment_target(_setdefault_target(retrieval_config).setdefault("vectorSearchConfiguration", {}))[
                "filter"
            ] = dict(first_call_filter)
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
            response_data: Final = _kb_response(response)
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

    def recover_rejected_search(
        self,
        rejection: httpx.Response,
        vector_store_search_optional_params: VectorStoreSearchOptionalRequestParams,
        litellm_params: Mapping[str, object],
    ) -> VectorStoreSearchOptionalRequestParams | BaseLLMException | None:
        if rejection.status_code != 400 or not _sent_remembered_exclusion(rejection):
            return None
        return _CallerFilterOnlyParams(**vector_store_search_optional_params, caller_filter_only=True)

    def search_again(
        self,
        response: httpx.Response,
        page: VectorStoreSearchResponse,
        sent: VectorStoreSearchOptionalRequestParams,
    ) -> SearchAgain | None:
        sent_body: Final = _sent_body(response)
        if sent_body is None or decoded_json_object(sent_body.get("retrievalQuery", {})).get("type") == "IMAGE":
            return None
        sent_search: Final = _vector_search_configuration(sent_body.get("retrievalConfiguration", {}))
        sent_count: Final = sent_search.get("numberOfResults")
        requested: Final = _whole_count(sent_count)
        if "rerankingConfiguration" in sent_search or (sent_count is not None and requested is None):
            return None
        hits: Final = tuple(_kb_response(response).get("retrievalResults") or ())
        wanted: Final = len(hits) if requested is None else requested
        if len(page.get("data") or []) >= wanted or len(hits) < wanted:
            return None
        dropped: Final = _dropped_modalities(hits)
        if dropped is None:
            return None
        follow_up_filter: Final = _without_modalities(sent_search.get("filter"), dropped)
        store: Final = _store(response.request.url)
        if follow_up_filter is None or not _may_follow_up(store, dropped):
            return None
        probe: Final = (time.monotonic(), dropped)
        _PROBES[store] = probe
        return SearchAgain(
            params={**sent, "max_num_results": wanted, "filters": dict(follow_up_filter)},
            keep=wanted,
            answered=lambda: _learn(store, probe),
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
