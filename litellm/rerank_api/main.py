import asyncio
import contextvars
from collections.abc import Awaitable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal

from pydantic import BaseModel, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.constants import CUSTOMER_USAGE_METADATA_KEY, EXACT_CACHE_PARTITION_METADATA_KEY
from litellm.litellm_core_utils.call_kwargs import http_client_of, logging_obj_of
from litellm.litellm_core_utils.core_helpers import as_str_mapping, require_attributes, str_param, unpackable_mapping
from litellm.litellm_core_utils.get_llm_provider_logic import declared_authenticating_provider
from litellm.litellm_core_utils.internal_call_metadata import MODEL_ACCESS_GROUP_METADATA_KEY
from litellm.litellm_core_utils.sensitive_data_masker import (
    SensitiveDataMasker,
    is_past_masking_depth,
    mask_credentials_in_payload,
)
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.llms.bedrock.rerank.handler import BedrockRerankHandler
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.llms.sagemaker.rerank.handler import SagemakerRerankHandler
from litellm.llms.together_ai.rerank.handler import TogetherAIRerank
from litellm.llms.watsonx.common_utils import IBMWatsonXMixin
from litellm.rerank_api.rerank_utils import get_optional_rerank_params
from litellm.secret_managers.main import get_secret, get_secret_str
from litellm.types.proxy.carried_budget_state import (
    KeyBudgetSnapshot,
    OrgBudgetSnapshot,
    TeamBudgetSnapshot,
    UserBudgetSnapshot,
)
from litellm.types.rerank import RerankResponse
from litellm.types.router import *
from litellm.types.utils import CallerCredentialField, StandardLoggingUserAPIKeyMetadata
from litellm.utils import ProviderConfigManager, client, exception_type

_PROVIDERS_RESOLVING_THEIR_OWN_RERANK_BASE: Final = (
    litellm.LlmProviders.DASHSCOPE,
    litellm.LlmProviders.QWENCLOUD,
    litellm.LlmProviders.QWEN_AI_PLATFORM,
)

_RERANK_INPUT: Final = frozenset(("query", "documents"))
_REQUEST_HEADERS: Final = frozenset(("headers", "extra_headers"))
_REQUEST_SNAPSHOT: Final = "proxy_server_request"
_PROXY_METADATA: Final = "metadata"
_REQUEST_BODY_PARAMS: Final = frozenset((*_RERANK_INPUT, _PROXY_METADATA))
_PROXY_PARAMS: Final = frozenset((*_REQUEST_BODY_PARAMS, _REQUEST_SNAPSHOT))
_PROXY_FIELD_NAME_LISTS: Final = ("caller_credential_fields", "credential_fields")
_FIELD_NAMES: Final = TypeAdapter(tuple[CallerCredentialField, ...])
_RECORD_LIST: Final = TypeAdapter(Sequence[object])
_BUDGET_SNAPSHOT_FIELDS: Final = tuple(
    chain.from_iterable(
        snapshot.model_fields.values()
        for snapshot in (KeyBudgetSnapshot, TeamBudgetSnapshot, UserBudgetSnapshot, OrgBudgetSnapshot)
    )
)
_NON_CREDENTIAL_FIELDS: Final = frozenset(
    {
        "user_api_key",
        *StandardLoggingUserAPIKeyMetadata.__annotations__,
        "user_api_key_object_permission_id",
        "user_api_key_team_object_permission_id",
        "access_groups",
        "cache_key",
        "partition_key",
        "return_token_count",
        "sort_key",
        "token_count",
        "token_limit",
    }
)


class _RerankCredentialNames(SensitiveDataMasker):
    def is_sensitive_key(
        self,
        key: str,
        excluded_keys: set[str] | None = None,  # mutable-ok: the signature it overrides
    ) -> bool:
        return super().is_sensitive_key(key, {*_NON_CREDENTIAL_FIELDS, *(excluded_keys or ())})


_CREDENTIAL_NAMES: Final = _RerankCredentialNames(
    extra_sensitive_patterns=frozenset(
        ("apikey", "passwd", "pwd", "passphrase", "jwt", "bearer", "signature", "pat", "dsn", "sas")
    ),
    split_camel_case=True,
    visible_prefix=0,
    visible_suffix=0,
)


@dataclass(frozen=True, slots=True)
class _ProxyRecord:
    readable: frozenset[str]
    records: Mapping[str, "_ProxyRecord"]
    record_lists: Mapping[str, "_ProxyRecord"]


_NO_RECORDS: Final[Mapping[str, _ProxyRecord]] = MappingProxyType({})
_PERMISSION_RECORD: Final = _ProxyRecord(
    frozenset(("agent_access_groups", "mcp_access_groups")), _NO_RECORDS, _NO_RECORDS
)
_CUSTOMER_SCOPE_RECORD: Final = _ProxyRecord(frozenset(("key",)), _NO_RECORDS, _NO_RECORDS)
_CUSTOMER_HIERARCHY_RECORD: Final = _ProxyRecord(
    frozenset(),
    _NO_RECORDS,
    MappingProxyType({"scopes": _CUSTOMER_SCOPE_RECORD, "team_scopes": _CUSTOMER_SCOPE_RECORD}),
)
_KEY_RECORD: Final = _ProxyRecord(
    frozenset(
        ("access_group_ids", "key_alias", "key_id", "key_rotation_at", "key_type", "matched_model_access_groups")
    ),
    MappingProxyType(
        {
            "customer_hierarchy": _CUSTOMER_HIERARCHY_RECORD,
            "end_user_object_permission": _PERMISSION_RECORD,
            "object_permission": _PERMISSION_RECORD,
            "team_object_permission": _PERMISSION_RECORD,
        }
    ),
    _NO_RECORDS,
)
_PROXY_METADATA_RECORD: Final = _ProxyRecord(
    frozenset(
        (
            CUSTOMER_USAGE_METADATA_KEY,
            EXACT_CACHE_PARTITION_METADATA_KEY,
            MODEL_ACCESS_GROUP_METADATA_KEY,
            *(field.serialization_alias for field in _BUDGET_SNAPSHOT_FIELDS if field.serialization_alias),
        )
    ),
    MappingProxyType({"user_api_key_auth": _KEY_RECORD, "user_api_key_customer_hierarchy": _CUSTOMER_HIERARCHY_RECORD}),
    _NO_RECORDS,
)


def _params_safe_to_log(optional_rerank_params: Mapping[str, object]) -> Mapping[str, object]:
    return {
        name: _request_snapshot_safe_to_log(value) if name == _REQUEST_SNAPSHOT else value
        for name, value in _request_body_safe_to_log(optional_rerank_params, _PROXY_PARAMS).items()
    }


def _request_body_safe_to_log(request: Mapping[str, object], unmasked: frozenset[str]) -> Mapping[str, object]:
    return {
        name: _proxy_record_safe_to_log(name, value, _PROXY_METADATA_RECORD, depth=0)
        if name == _PROXY_METADATA
        else value
        for name, value in _request_fields_safe_to_log(request, unmasked).items()
    }


def _proxy_record_safe_to_log(name: str, value: object, record: _ProxyRecord, depth: int) -> object:
    fields: Final = as_str_mapping(value.model_dump()) if isinstance(value, BaseModel) else as_str_mapping(value)
    if fields is None or is_past_masking_depth(depth):
        return _field_safe_to_log(name, value, depth)
    special: Final = frozenset((*record.readable, *record.records, *record.record_lists))
    other_fields: Final = _fields_safe_to_log(
        {field: item for field, item in fields.items() if field not in special}, depth
    )
    return {
        field: mask_credentials_in_payload(item, _CREDENTIAL_NAMES, depth=depth + 1)
        if field in record.readable
        else _proxy_record_safe_to_log(field, item, record.records[field], depth + 1)
        if field in record.records
        else _proxy_record_list_safe_to_log(field, item, record.record_lists[field], depth + 1)
        if field in record.record_lists
        else other_fields[field]
        for field, item in fields.items()
    }


def _proxy_record_list_safe_to_log(name: str, value: object, record: _ProxyRecord, depth: int) -> object:
    if is_past_masking_depth(depth):
        return _field_safe_to_log(name, value, depth)
    try:
        items: Final = _RECORD_LIST.validate_python(value, strict=True)
    except ValidationError:
        return _field_safe_to_log(name, value, depth)
    safe_items: Final = tuple(_proxy_record_safe_to_log(name, item, record, depth + 1) for item in items)
    return safe_items if isinstance(items, tuple) else list(safe_items)


def _field_safe_to_log(name: str, value: object, depth: int) -> object:
    return _fields_safe_to_log({name: value}, depth - 1)[name]


def _fields_safe_to_log(fields: Mapping[str, object], depth: int) -> Mapping[str, object]:
    return as_str_mapping(mask_credentials_in_payload(fields, _CREDENTIAL_NAMES, depth=depth)) or {}


def _request_fields_safe_to_log(request: Mapping[str, object], unmasked: frozenset[str]) -> Mapping[str, object]:
    return {
        name: value if name in unmasked else mask_credentials_in_payload(value, _CREDENTIAL_NAMES)
        for name, value in request.items()
        if name not in _REQUEST_HEADERS and not _CREDENTIAL_NAMES.is_sensitive_key(name)
    }


def _request_snapshot_safe_to_log(value: object) -> object:
    snapshot: Final = as_str_mapping(value)
    body: Final = as_str_mapping(snapshot.get("body")) if snapshot is not None else None
    if snapshot is None or body is None:
        return mask_credentials_in_payload(value, _CREDENTIAL_NAMES)
    request_line: Final = {name: item for name, item in snapshot.items() if name != "body"}
    return {
        **_fields_safe_to_log(request_line, depth=0),
        **_proxy_field_names(request_line),
        "body": _request_body_safe_to_log(body, _REQUEST_BODY_PARAMS),
    }


def _proxy_field_names(request_line: Mapping[str, object]) -> Mapping[str, object]:
    validated: Final = {name: _field_names(request_line.get(name)) for name in _PROXY_FIELD_NAME_LISTS}
    return {name: names for name, names in validated.items() if names is not None}


def _field_names(value: object) -> tuple[CallerCredentialField, ...] | None:
    try:
        return _FIELD_NAMES.validate_python(value, strict=True)
    except ValidationError:
        return None


####### ENVIRONMENT VARIABLES ###################
# Initialize any necessary instances or variables here
together_rerank: Final = TogetherAIRerank()
bedrock_rerank: Final = BedrockRerankHandler()
sagemaker_rerank: Final = SagemakerRerankHandler()
base_llm_http_handler = BaseLLMHTTPHandler()
#################################################


@client
async def arerank(
    model: str,
    query: str,
    documents: list[str | dict[str, object]],
    custom_llm_provider: (
        Literal["cohere", "together_ai", "deepinfra", "fireworks_ai", "voyage", "watsonx"] | None
    ) = None,
    top_n: int | None = None,
    rank_fields: list[str] | None = None,
    return_documents: bool | None = None,
    max_chunks_per_doc: int | None = None,
    **kwargs: object,
) -> RerankResponse | Awaitable[RerankResponse]:
    """
    Async: Reranks a list of documents based on their relevance to the query

    The returned response carries this call's cost in ``response._hidden_params.get("response_cost")``,
    which may be None when the cost is unavailable. Success callbacks receive the same value in
    ``kwargs["response_cost"]``. They run in the background and may still be pending when this coroutine
    returns, so a ledger or exporter written from a callback may be incomplete at that point. A caller
    that needs that write done must wait for an acknowledgment from its own callback.
    ``CustomLogger.log_post_api_call`` is not a final-cost hook.
    """
    _custom_llm_provider: str | None = None
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["arerank"] = True

        declared_provider: Final = declared_authenticating_provider(model, custom_llm_provider)
        if declared_provider is not None:
            _custom_llm_provider = declared_provider  # rebind-ok: see pre-declaration above
        else:
            _, _custom_llm_provider, _, _ = litellm.get_llm_provider(  # rebind-ok: see pre-declaration above
                model=model,
                custom_llm_provider=custom_llm_provider,
                api_base=str_param(kwargs, "api_base"),
            )

        func: Final = partial(
            rerank,
            model,
            query,
            documents,
            custom_llm_provider,
            top_n,
            rank_fields,
            return_documents,
            max_chunks_per_doc,
            **kwargs,
        )

        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)

        if isinstance(init_response, Coroutine):
            response = await init_response
        else:
            response = init_response
        return response
    except Exception as e:
        raise exception_type(
            model=model,
            custom_llm_provider=_custom_llm_provider or custom_llm_provider,
            original_exception=e,
        )


@client
def rerank(
    model: str,
    query: str,
    documents: list[str | dict[str, object]],
    custom_llm_provider: (
        Literal[
            "cohere",
            "together_ai",
            "azure_ai",
            "infinity",
            "litellm_proxy",
            "hosted_vllm",
            "deepinfra",
            "fireworks_ai",
            "voyage",
            "watsonx",
        ]
        | None
    ) = None,
    top_n: int | None = None,
    rank_fields: list[str] | None = None,
    return_documents: bool | None = True,
    max_chunks_per_doc: int | None = None,
    max_tokens_per_doc: int | None = None,
    **kwargs: object,
) -> RerankResponse | Awaitable[RerankResponse]:
    """
    Reranks a list of documents based on their relevance to the query

    The returned response carries this call's cost in ``response._hidden_params.get("response_cost")``,
    which may be None when the cost is unavailable. Success callbacks receive the same value in
    ``kwargs["response_cost"]``. They run on a background logging thread and may still be pending when
    this function returns, so a ledger or exporter written from a callback may be incomplete at that point.
    A caller that needs that write done must wait for an acknowledgment from its own callback.
    ``CustomLogger.log_post_api_call`` is not a final-cost hook.
    """
    # `instruction` is read from kwargs rather than declared as a named param.
    # The router forwards rerank calls via an untyped `**kwargs` unpack, and a
    # typed named param there would trip the basedpyright budget gate without
    # adding real safety; it stays typed downstream via get_optional_rerank_params.
    instruction: Final = str_param(kwargs, "instruction")
    raw_headers: Final = kwargs.get("headers")
    headers: Final = require_attributes(raw_headers, dict[str, object], "keys") if raw_headers else None
    raw_logging_obj: Final = kwargs.get("litellm_logging_obj")
    litellm_call_id: Final = kwargs.get("litellm_call_id", None)
    proxy_server_request: Final = kwargs.get("proxy_server_request", None)
    model_info: Final = kwargs.get("model_info", None)
    user: Final = kwargs.get("user", None)
    client: Final = http_client_of(kwargs.get("client", None))
    _custom_llm_provider: str | None = None  # rebind-ok: set by the get_llm_provider unpack; read in the except
    try:
        _is_async: Final = kwargs.pop("arerank", False) is True
        optional_params: Final = GenericLiteLLMParams(**kwargs)
        # Params that are unique to specific versions of the client for the rerank call
        unique_version_params: Final = {
            "max_chunks_per_doc": max_chunks_per_doc,
            "max_tokens_per_doc": max_tokens_per_doc,
        }
        present_version_params: Final = [k for k, v in unique_version_params.items() if v is not None]

        (
            model,
            _custom_llm_provider,  # rebind-ok: see pre-declaration above
            dynamic_api_key,
            dynamic_api_base,
        ) = litellm.get_llm_provider(
            model=model,
            custom_llm_provider=custom_llm_provider,
            api_base=optional_params.api_base,
            api_key=optional_params.api_key,
            litellm_params=optional_params,
        )

        rerank_provider_config: Final[BaseRerankConfig] = ProviderConfigManager.get_provider_rerank_config(
            model=model,
            provider=litellm.LlmProviders(_custom_llm_provider),
            api_base=optional_params.api_base,
            present_version_params=present_version_params,
        )

        optional_rerank_params: Final[dict[str, object]] = get_optional_rerank_params(
            rerank_provider_config=rerank_provider_config,
            model=model,
            drop_params=bool(kwargs.get("drop_params") or litellm.drop_params),
            query=query,
            documents=documents,
            custom_llm_provider=_custom_llm_provider,
            top_n=top_n,
            rank_fields=rank_fields,
            return_documents=return_documents,
            max_chunks_per_doc=max_chunks_per_doc,
            max_tokens_per_doc=max_tokens_per_doc,
            instruction=instruction,
            non_default_params=kwargs,
        )
        logged_rerank_params: Final = _params_safe_to_log(optional_rerank_params)
        verbose_logger.debug("optional_rerank_params: %s", logged_rerank_params)
        if isinstance(optional_params.timeout, str):
            optional_params.timeout = float(optional_params.timeout)

        model_response: Final = RerankResponse()

        rerank_litellm_params: Final = dict[str, object](
            {
                "litellm_call_id": litellm_call_id,
                "proxy_server_request": proxy_server_request,
                "model_info": model_info,
                "preset_cache_key": None,
                "stream_response": {},
                **optional_params.model_dump(exclude_unset=True),
            }
        )

        litellm_logging_obj: Final = logging_obj_of(raw_logging_obj)
        litellm_logging_obj.update_from_kwargs(
            kwargs=kwargs,
            model=model,
            user=user,
            optional_params=dict(logged_rerank_params),
            litellm_params=dict(rerank_litellm_params),
            custom_llm_provider=_custom_llm_provider,
        )

        # Implement rerank logic here based on the custom_llm_provider
        if (
            _custom_llm_provider == litellm.LlmProviders.COHERE
            or _custom_llm_provider == litellm.LlmProviders.LITELLM_PROXY
        ):
            # Implement Cohere rerank logic
            api_key: str | None = dynamic_api_key or optional_params.api_key or litellm.api_key

            api_base: str | None = (
                dynamic_api_base
                or optional_params.api_base
                or litellm.api_base
                or get_secret("COHERE_API_BASE")
                or "https://api.cohere.com"
            )

            if api_base is None:
                raise Exception("Invalid api base. api_base=None. Set in call or via `COHERE_API_BASE` env var.")
            response = base_llm_http_handler.rerank(
                model=model,
                custom_llm_provider=_custom_llm_provider,
                provider_config=rerank_provider_config,
                optional_rerank_params=optional_rerank_params,
                logging_obj=litellm_logging_obj,
                timeout=optional_params.timeout,
                api_key=api_key,
                api_base=api_base,
                _is_async=_is_async,
                headers=headers or litellm.headers or {},
                client=client,
                model_response=model_response,
                litellm_params=rerank_litellm_params,
            )
        elif _custom_llm_provider == litellm.LlmProviders.AZURE_AI:
            api_base = (
                dynamic_api_base  # for deepinfra/perplexity/anyscale/groq/friendliai we check in get_llm_provider and pass in the api base from there
                or optional_params.api_base
                or litellm.api_base
                or get_secret("AZURE_AI_API_BASE")
            )
            response = base_llm_http_handler.rerank(
                model=model,
                custom_llm_provider=_custom_llm_provider,
                optional_rerank_params=optional_rerank_params,
                provider_config=rerank_provider_config,
                logging_obj=litellm_logging_obj,
                timeout=optional_params.timeout,
                api_key=dynamic_api_key or optional_params.api_key,
                api_base=api_base,
                _is_async=_is_async,
                headers=headers or litellm.headers or {},
                client=client,
                model_response=model_response,
                litellm_params=rerank_litellm_params,
            )
        elif _custom_llm_provider == litellm.LlmProviders.INFINITY:
            # Implement Infinity rerank logic
            api_key = dynamic_api_key or optional_params.api_key or litellm.api_key

            api_base = (
                dynamic_api_base or optional_params.api_base or litellm.api_base or get_secret_str("INFINITY_API_BASE")
            )

            if api_base is None:
                raise Exception("Invalid api base. api_base=None. Set in call or via `INFINITY_API_BASE` env var.")

            response = base_llm_http_handler.rerank(
                model=model,
                custom_llm_provider=_custom_llm_provider,
                provider_config=rerank_provider_config,
                optional_rerank_params=optional_rerank_params,
                logging_obj=litellm_logging_obj,
                timeout=optional_params.timeout,
                api_key=dynamic_api_key or optional_params.api_key,
                api_base=api_base,
                _is_async=_is_async,
                headers=headers or litellm.headers or {},
                client=client,
                model_response=model_response,
                litellm_params=rerank_litellm_params,
            )
        elif _custom_llm_provider == litellm.LlmProviders.TOGETHER_AI:
            # Implement Together AI rerank logic
            api_key = (
                dynamic_api_key
                or optional_params.api_key
                or litellm.togetherai_api_key
                or get_secret("TOGETHERAI_API_KEY")
                or litellm.api_key
            )

            if api_key is None:
                raise ValueError("TogetherAI API key is required, please set 'TOGETHERAI_API_KEY' in your environment")

            api_base = dynamic_api_base or optional_params.api_base or litellm.api_base or "https://api.together.ai/v1"

            response = together_rerank.rerank(
                model=model,
                query=query,
                documents=documents,
                top_n=top_n,
                rank_fields=rank_fields,
                return_documents=return_documents,
                max_chunks_per_doc=max_chunks_per_doc,
                api_key=api_key,
                api_base=api_base,
                _is_async=_is_async,
            )
        elif _custom_llm_provider == litellm.LlmProviders.JINA_AI:
            if dynamic_api_key is None:
                raise ValueError("Jina AI API key is required, please set 'JINA_AI_API_KEY' in your environment")

            api_base = (
                dynamic_api_base or optional_params.api_base or litellm.api_base or get_secret("BEDROCK_API_BASE")
            )

            response = base_llm_http_handler.rerank(
                model=model,
                custom_llm_provider=_custom_llm_provider,
                optional_rerank_params=optional_rerank_params,
                logging_obj=litellm_logging_obj,
                provider_config=rerank_provider_config,
                timeout=optional_params.timeout,
                api_key=dynamic_api_key or optional_params.api_key,
                api_base=api_base,
                _is_async=_is_async,
                headers=headers or litellm.headers or {},
                client=client,
                model_response=model_response,
                litellm_params=rerank_litellm_params,
            )
        elif _custom_llm_provider == litellm.LlmProviders.NVIDIA_NIM:
            if dynamic_api_key is None:
                raise ValueError("Nvidia NIM API key is required, please set 'NVIDIA_NIM_API_KEY' in your environment")

            # Note: For rerank, the base URL is different from chat/embeddings
            # Rerank uses ai.api.nvidia.com instead of integrate.api.nvidia.com
            api_base = (
                optional_params.api_base
                or get_secret("NVIDIA_NIM_API_BASE")
                or "https://ai.api.nvidia.com"  # Default for rerank
            )

            response = base_llm_http_handler.rerank(
                model=model,
                custom_llm_provider=_custom_llm_provider,
                optional_rerank_params=optional_rerank_params,
                logging_obj=litellm_logging_obj,
                provider_config=rerank_provider_config,
                timeout=optional_params.timeout,
                api_key=dynamic_api_key or optional_params.api_key,
                api_base=api_base,
                _is_async=_is_async,
                headers=headers or litellm.headers or {},
                client=client,
                model_response=model_response,
                litellm_params=rerank_litellm_params,
            )
        elif _custom_llm_provider == litellm.LlmProviders.BEDROCK:
            api_base = (
                dynamic_api_base or optional_params.api_base or litellm.api_base or get_secret("BEDROCK_API_BASE")
            )

            # Merge headers and extra_headers if both are provided
            merged_headers = headers or litellm.headers or {}
            extra_headers_from_kwargs: Final = kwargs.get("extra_headers")
            if extra_headers_from_kwargs:
                merged_headers = {**merged_headers, **unpackable_mapping(extra_headers_from_kwargs)}

            response = bedrock_rerank.rerank(
                model=model,
                query=query,
                documents=documents,
                top_n=top_n,
                rank_fields=rank_fields,
                return_documents=return_documents,
                max_chunks_per_doc=max_chunks_per_doc,
                _is_async=_is_async,
                optional_params=optional_params.model_dump(exclude_unset=True),
                timeout=optional_params.timeout,
                api_base=api_base,
                extra_headers=merged_headers,
                logging_obj=litellm_logging_obj,
                client=client,
            )
        elif _custom_llm_provider == litellm.LlmProviders.SAGEMAKER:
            return sagemaker_rerank.rerank(
                model=model,
                optional_rerank_params=optional_rerank_params,
                optional_params=optional_params.model_dump(exclude_unset=True),
                logging_obj=litellm_logging_obj,
                _is_async=_is_async,
                timeout=optional_params.timeout,
                api_base=dynamic_api_base or optional_params.api_base,
                extra_headers={
                    **(headers or litellm.headers or {}),
                    **unpackable_mapping(kwargs.get("extra_headers") or {}),
                },
                client=client,
            )
        elif _custom_llm_provider == litellm.LlmProviders.HOSTED_VLLM:
            # Implement Hosted VLLM rerank logic
            api_key = dynamic_api_key or optional_params.api_key or get_secret_str("HOSTED_VLLM_API_KEY")

            api_base = dynamic_api_base or optional_params.api_base or get_secret_str("HOSTED_VLLM_API_BASE")

            if api_base is None:
                raise ValueError(
                    "api_base must be provided for Hosted VLLM rerank. Set in call or via HOSTED_VLLM_API_BASE env var."
                )

            response = base_llm_http_handler.rerank(
                model=model,
                custom_llm_provider=_custom_llm_provider,
                provider_config=rerank_provider_config,
                optional_rerank_params=optional_rerank_params,
                logging_obj=litellm_logging_obj,
                timeout=optional_params.timeout,
                api_key=api_key,
                api_base=api_base,
                _is_async=_is_async,
                headers=headers or litellm.headers or {},
                client=client,
                model_response=model_response,
                litellm_params=rerank_litellm_params,
            )

        elif _custom_llm_provider == litellm.LlmProviders.DEEPINFRA:
            api_key = dynamic_api_key or optional_params.api_key or get_secret_str("DEEPINFRA_API_KEY")

            api_base = dynamic_api_base or optional_params.api_base or get_secret_str("DEEPINFRA_API_BASE")

            if api_base is None:
                raise ValueError(
                    "api_base must be provided for Deepinfra rerank. Set in call or via DEEPINFRA_API_BASE env var."
                )

            response = base_llm_http_handler.rerank(
                model=model,
                custom_llm_provider=_custom_llm_provider,
                provider_config=rerank_provider_config,
                optional_rerank_params=optional_rerank_params,
                logging_obj=litellm_logging_obj,
                timeout=optional_params.timeout,
                api_key=api_key,
                api_base=api_base,
                _is_async=_is_async,
                headers=headers or litellm.headers or {},
                client=client,
                model_response=model_response,
                litellm_params=rerank_litellm_params,
            )
        elif _custom_llm_provider == litellm.LlmProviders.FIREWORKS_AI:
            api_key = (
                dynamic_api_key
                or optional_params.api_key
                or get_secret_str("FIREWORKS_API_KEY")
                or get_secret_str("FIREWORKS_AI_API_KEY")
                or get_secret_str("FIREWORKSAI_API_KEY")
                or get_secret_str("FIREWORKS_AI_TOKEN")
            )

            api_base = dynamic_api_base or optional_params.api_base or get_secret_str("FIREWORKS_AI_API_BASE")

            response = base_llm_http_handler.rerank(
                model=model,
                custom_llm_provider=_custom_llm_provider,
                provider_config=rerank_provider_config,
                optional_rerank_params=optional_rerank_params,
                logging_obj=litellm_logging_obj,
                timeout=optional_params.timeout,
                api_key=api_key,
                api_base=api_base,
                _is_async=_is_async,
                headers=headers or litellm.headers or {},
                client=client,
                model_response=model_response,
                litellm_params=rerank_litellm_params,
            )
        elif _custom_llm_provider == litellm.LlmProviders.VOYAGE:
            api_key = (
                dynamic_api_key
                or optional_params.api_key
                or get_secret_str("VOYAGE_API_KEY")
                or get_secret_str("VOYAGE_AI_API_KEY")
            )

            api_base = dynamic_api_base or optional_params.api_base or get_secret_str("VOYAGE_API_BASE")

            response = base_llm_http_handler.rerank(
                model=model,
                custom_llm_provider=_custom_llm_provider,
                provider_config=rerank_provider_config,
                optional_rerank_params=optional_rerank_params,
                logging_obj=litellm_logging_obj,
                timeout=optional_params.timeout,
                api_key=api_key,
                api_base=api_base,
                _is_async=_is_async,
                headers=headers or litellm.headers or {},
                client=client,
                model_response=model_response,
                litellm_params=rerank_litellm_params,
            )
        elif _custom_llm_provider == litellm.LlmProviders.WATSONX:
            credentials: Final = IBMWatsonXMixin.get_watsonx_credentials(
                optional_params=dict(optional_params),
                api_key=dynamic_api_key,
                api_base=dynamic_api_base,
            )

            api_key = credentials["api_key"]
            api_base = credentials["api_base"]

            if credentials.get("token") is not None:
                optional_rerank_params["token"] = credentials["token"]

            response = base_llm_http_handler.rerank(
                model=model,
                custom_llm_provider=_custom_llm_provider,
                provider_config=rerank_provider_config,
                optional_rerank_params=optional_rerank_params,
                logging_obj=litellm_logging_obj,
                timeout=optional_params.timeout,
                api_key=api_key,
                api_base=api_base,
                _is_async=_is_async,
                headers=headers or litellm.headers or {},
                client=client,
                model_response=model_response,
                litellm_params=rerank_litellm_params,
            )
        else:
            # Generic handler for all providers that use base_llm_http_handler
            # Provider-specific logic (API key validation, URL generation, etc.)
            # is handled in the respective transformation configs

            # Check if the provider is actually supported
            # If rerank_provider_config is a default CohereRerankConfig but the provider is not Cohere or litellm_proxy,
            # it means the provider is not supported
            if (
                (
                    isinstance(rerank_provider_config, litellm.CohereRerankConfig)
                    or isinstance(rerank_provider_config, litellm.CohereRerankV2Config)
                )
                and _custom_llm_provider != "cohere"
                and _custom_llm_provider != "litellm_proxy"
            ):
                raise ValueError(f"Unsupported provider: {_custom_llm_provider}")

            response = base_llm_http_handler.rerank(
                model=model,
                custom_llm_provider=_custom_llm_provider,
                provider_config=rerank_provider_config,
                optional_rerank_params=optional_rerank_params,
                logging_obj=litellm_logging_obj,
                timeout=optional_params.timeout,
                api_key=dynamic_api_key or optional_params.api_key,
                api_base=(
                    optional_params.api_base or dynamic_api_base
                    if _custom_llm_provider in _PROVIDERS_RESOLVING_THEIR_OWN_RERANK_BASE
                    else dynamic_api_base or optional_params.api_base
                ),
                _is_async=_is_async,
                headers=headers or litellm.headers or {},
                client=client,
                model_response=model_response,
                litellm_params=rerank_litellm_params,
            )

        # Placeholder return
        return response
    except Exception as e:
        verbose_logger.error("Error in rerank: %s", e)
        raise exception_type(
            model=model,
            custom_llm_provider=_custom_llm_provider or custom_llm_provider,
            original_exception=e,
        )
