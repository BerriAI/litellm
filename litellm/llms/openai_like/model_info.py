import asyncio
import hashlib
import json
import weakref
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Annotated, Final, Generic, Protocol, TypeAlias, TypeVar, cast

import httpx
from pydantic import BeforeValidator, ConfigDict, JsonValue, TypeAdapter, ValidationError, field_serializer

from litellm._logging import verbose_logger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.utils import add_path_to_api_base

UPSTREAM_MODEL_INFO_FIELDS: Final = "upstream_model_info_fields"
MODEL_INFO_REFRESH_SECONDS: Final = 300
MODEL_INFO_REFRESH_CONCURRENCY: Final = 8
MODEL_INFO_DISCOVERY_PROVIDERS: Final = frozenset({"hosted_vllm", "openai", "text-completion-openai", "openai_like"})
_EMPTY_LIMITS: Final[Mapping[str, int]] = MappingProxyType({})
_METADATA_FIELDS: Final = TypeAdapter(Sequence[object])
_DISCOVERY_TIMEOUT: Final = httpx.Timeout(5.0)
_FETCH_LOCKS: Final[weakref.WeakValueDictionary[tuple[asyncio.AbstractEventLoop, str], asyncio.Lock]] = (
    weakref.WeakValueDictionary()
)


def _positive_limit(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


TokenLimit: TypeAlias = Annotated[int | None, BeforeValidator(_positive_limit)]


class _ModelCard(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    max_model_len: TokenLimit = None
    context_length: TokenLimit = None
    max_input_tokens: TokenLimit = None
    max_output_tokens: TokenLimit = None
    name: JsonValue = None
    description: JsonValue = None
    meta: JsonValue = None

    def token_limits(self) -> Mapping[str, int]:
        context: Final = self.max_model_len or self.context_length
        input_limit: Final = self.max_input_tokens or context
        output_limit: Final = self.max_output_tokens or context
        return MappingProxyType(
            {
                key: value
                for key, value in (
                    ("max_tokens", context),
                    ("max_input_tokens", min(input_limit, context) if input_limit and context else input_limit),
                    ("max_output_tokens", min(output_limit, context) if output_limit and context else output_limit),
                )
                if value is not None
            }
        )

    def metadata(self, fields: tuple[str, ...]) -> Mapping[str, JsonValue]:
        return select_model_card_metadata(
            {"name": self.name, "description": self.description, "meta": self.meta}, fields
        )


def select_model_card_metadata(metadata: Mapping[str, JsonValue], fields: tuple[str, ...]) -> Mapping[str, JsonValue]:
    display: Final = {"name": metadata.get("name"), "description": metadata.get("description")}
    meta_paths: Final = tuple(tuple(field.split(".")[1:]) for field in fields if field.startswith("meta."))
    meta: Final = _select_metadata(metadata.get("meta"), meta_paths)
    return {
        **{key: value for key, value in display.items() if key in fields and isinstance(value, str)},
        **({"meta": meta} if meta else {}),
    }


def _select_metadata(value: JsonValue, paths: tuple[tuple[str, ...], ...]) -> JsonValue:
    if not isinstance(value, dict):
        return {}
    keys: Final = frozenset(path[0] for path in paths if path and path[0] in value)
    selected: Final = {
        key: value[key]
        if (key,) in paths
        else _select_metadata(value[key], tuple(path[1:] for path in paths if path[0] == key))
        for key in keys
    }
    return {key: item for key, item in selected.items() if (key,) in paths or item}


def upstream_model_info_fields(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    try:
        fields: Final = _METADATA_FIELDS.validate_python(value, strict=True)
    except ValidationError:
        return ()
    return tuple(field for field in fields if isinstance(field, str) and "*" not in field and all(field.split(".")))


class _ModelList(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[_ModelCard, ...] = ()


class ModelLimitsCache(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: object, *, ttl: float) -> None: ...


_Catalog = TypeVar("_Catalog")


class _CachedCatalog(LiteLLMBaseModel, Generic[_Catalog]):
    model_config = ConfigDict(frozen=True)

    by_model: _Catalog | None


class _CachedModelCards(_CachedCatalog[_ModelList]):
    @field_serializer("by_model")
    def _serialize_limits(self, models: _ModelList | None) -> Mapping[str, Mapping[str, int]] | None:
        return None if models is None else {card.id: dict(card.token_limits()) for card in reversed(models.data)}


def _fetch_lock(cache_key: str) -> asyncio.Lock:
    return _FETCH_LOCKS.setdefault((asyncio.get_running_loop(), cache_key), asyncio.Lock())


async def _fetch_catalog(
    *,
    cache_key: str,
    url: str,
    headers: Mapping[str, str],
    parse: Callable[[bytes], _Catalog],
    client: AsyncHTTPHandler,
    cache: ModelLimitsCache,
    entry_type: type[_CachedCatalog[_Catalog]],
    timeout: httpx.Timeout,
) -> _Catalog | None:
    try:
        response: Final = await client.get(
            url=url,
            headers=dict(headers),
            timeout=timeout,
            follow_redirects=False,
            max_response_bytes=2 * 1024 * 1024,
        )
        response.raise_for_status()
        catalog: Final = parse(response.content)
    except Exception:  # noqa: BLE001  # optional upstream metadata must not interrupt proxy refresh
        verbose_logger.debug("Could not discover upstream model info")
        cache.set_cache(cache_key, entry_type(by_model=None), ttl=60)
        return None

    cache.set_cache(cache_key, entry_type(by_model=catalog), ttl=MODEL_INFO_REFRESH_SECONDS)
    return catalog


async def _get_cached_catalog(
    *,
    url: str,
    headers: Mapping[str, str],
    parse: Callable[[bytes], _Catalog],
    client: AsyncHTTPHandler,
    cache: ModelLimitsCache,
    entry_type: type[_CachedCatalog[_Catalog]],
    namespace: str,
    timeout: httpx.Timeout,
) -> _Catalog | None:
    cache_key: Final = namespace + hashlib.sha256(json.dumps((url, sorted(headers.items()))).encode()).hexdigest()
    cached: Final = cache.get_cache(cache_key)
    if isinstance(cached, entry_type):
        return cast(_CachedCatalog[_Catalog], cached).by_model  # cast-ok: checked against the specialized entry type
    async with _fetch_lock(cache_key):
        fetched_while_waiting: Final = cache.get_cache(cache_key)
        if isinstance(fetched_while_waiting, entry_type):
            return cast(  # cast-ok: checked against the specialized entry type
                _CachedCatalog[_Catalog], fetched_while_waiting
            ).by_model
        return await _fetch_catalog(
            cache_key=cache_key,
            url=url,
            headers=headers,
            parse=parse,
            client=client,
            cache=cache,
            entry_type=entry_type,
            timeout=timeout,
        )


async def get_cached_model_limits(
    *,
    url: str,
    headers: Mapping[str, str],
    parse: Callable[[bytes], Mapping[str, Mapping[str, int]]],
    client: AsyncHTTPHandler,
    cache: ModelLimitsCache,
    timeout: httpx.Timeout = _DISCOVERY_TIMEOUT,
) -> Mapping[str, Mapping[str, int]] | None:
    return await _get_cached_catalog(
        url=url,
        headers=headers,
        parse=parse,
        client=client,
        cache=cache,
        entry_type=_CachedCatalog[Mapping[str, Mapping[str, int]]],
        namespace="upstream_model_info:",
        timeout=timeout,
    )


async def get_openai_compatible_model_info(
    *,
    model: str,
    api_base: str,
    headers: Mapping[str, str],
    client: AsyncHTTPHandler,
    cache: ModelLimitsCache,
) -> Mapping[str, int] | None:
    info: Final = await discover_openai_compatible_model_info(
        model=model, api_base=api_base, headers=headers, client=client, cache=cache, fields=()
    )
    return None if info is None else info[0]


async def discover_openai_compatible_model_info(
    *,
    model: str,
    api_base: str,
    headers: Mapping[str, str],
    client: AsyncHTTPHandler,
    cache: ModelLimitsCache,
    fields: tuple[str, ...],
) -> tuple[Mapping[str, int], Mapping[str, JsonValue]] | None:
    models: Final = await _get_cached_catalog(
        url=add_path_to_api_base(api_base, "/v1/models"),
        headers=headers,
        parse=_ModelList.model_validate_json,
        client=client,
        cache=cache,
        entry_type=_CachedModelCards,
        namespace="upstream_openai_model_cards:",
        timeout=_DISCOVERY_TIMEOUT,
    )
    if models is None:
        return None
    card: Final = next((card for card in models.data if card.id == model), None)
    return (card.token_limits(), card.metadata(fields)) if card is not None else (_EMPTY_LIMITS, MappingProxyType({}))
