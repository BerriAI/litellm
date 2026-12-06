"""Codex's own catalog for the Codex release asking for `/v1/models`.

The proxy reads the two catalog files at the release's public tag on GitHub, and falls back to the copy bundled
with LiteLLM when that fetch fails, the release has no tag (dev builds report 0.0.0) or ``LITELLM_OFFLINE_MODE``
is on. For a tagged release, when the caller can list models whose every deployment sends its requests to OpenAI
itself, the proxy also asks OpenAI's Codex catalog endpoint, the one Codex reads, with such a deployment's key, and
lays OpenAI's entries over the release's for those models, so models OpenAI adds between Codex releases are
described the way Codex knows them.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from collections.abc import Awaitable, Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Generic, Protocol, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import ConfigDict

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.offline_mode import is_offline_mode
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # shared factory has untyped optional parameters
)
from litellm.proxy.common_utils.codex_model_catalog import (
    CODEX_BUNDLED_MODELS_PATH,
    CodexStockCatalog,
    CodexStockModel,
    bundled_codex_models,
    codex_base_instructions,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.base_model import LiteLLMBaseModel
from litellm.types.llms.custom_http import httpxSpecialProvider

if TYPE_CHECKING:
    from litellm.router import Router
    from litellm.types.router import DeploymentTypedDict

CODEX_RELEASE_FILE_URL: Final = (
    "https://raw.githubusercontent.com/openai/codex/rust-v{version}/codex-rs/models-manager/{file}"
)
CODEX_OPENAI_CATALOG_URL: Final = "https://chatgpt.com/backend-api/codex/models"
CODEX_FETCH_TIMEOUT_SECONDS: Final = 2.0
CODEX_FETCH_FAILURE_TTL_SECONDS: Final = 3600.0
CODEX_OPENAI_REFRESH_SECONDS: Final = 3600.0
CODEX_CACHED_VERSIONS: Final = 8
CODEX_REMEMBERED_FAILURES: Final = 256
CODEX_FETCHES_PER_MINUTE: Final = 6

OPENAI_API_HOST: Final = "api.openai.com"
_FEDRAMP_KEY_PREFIXES: Final = ("sk-proj-fedramp-", "sk-svcacct-fedramp-")
_BASE_PARAMS: Final = ("api_base", "base_url")
_RELEASE_VERSION: Final = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.]+)?")


@dataclass(frozen=True, slots=True)
class CodexStock:
    """`models_by_id` holds the catalog a listed id takes instead of `models`."""

    models: Mapping[str, CodexStockModel]
    instructions: str
    models_by_id: Mapping[str, Mapping[str, CodexStockModel]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class CodexOpenAIRoute:
    """The listed ids whose every deployment sends its requests to api.openai.com, and the key the first of them
    sends, which asks OpenAI's Codex catalog for the entries only those ids take."""

    api_key: str
    model_ids: frozenset[str]


_Key = TypeVar("_Key", bound=Hashable)
_Value = TypeVar("_Value")


class CodexCatalogClient(Protocol):
    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> Awaitable[httpx.Response]: ...


@cache
def bundled_codex_stock() -> CodexStock:
    return CodexStock(models=bundled_codex_models(), instructions=codex_base_instructions())


async def _release_file(client: CodexCatalogClient, version: str, file: str, timeout: float) -> str:
    response: Final = await client.get(CODEX_RELEASE_FILE_URL.format(version=version, file=file), timeout=timeout)
    return response.raise_for_status().content.decode("utf-8")


async def _release_stock(client: CodexCatalogClient, version: str, timeout: float) -> CodexStock:
    models_json, instructions = await asyncio.wait_for(
        asyncio.gather(
            _release_file(client, version, "models.json", timeout),
            _release_file(client, version, "prompt.md", timeout),
        ),
        timeout,
    )
    catalog: Final = CodexStockCatalog.model_validate_json(models_json)
    return CodexStock(
        models=MappingProxyType({model.slug: model for model in catalog.models}), instructions=instructions
    )


class _ModelMessages(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    instructions_template: str | None = None


class _InstructionsCopy(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    base_instructions: str | None = None
    model_messages: _ModelMessages | None = None


def _without_instructions_copy(model: CodexStockModel) -> CodexStockModel:
    """OpenAI repeats each entry's `model_messages.instructions_template` as `base_instructions`, doubling the
    entry, while the release files carry only the template, so the copy is dropped to match them."""
    fields: Final = _InstructionsCopy.model_validate(model.model_dump(include={"base_instructions", "model_messages"}))
    template: Final = fields.model_messages.instructions_template if fields.model_messages is not None else None
    if fields.base_instructions is None or fields.base_instructions != template:
        return model
    return CodexStockModel.model_validate(model.model_dump(exclude_unset=True, exclude={"base_instructions"}))


async def _openai_models(
    client: CodexCatalogClient, version: str, api_key: str, timeout: float
) -> Mapping[str, CodexStockModel]:
    response: Final = await asyncio.wait_for(
        client.get(
            CODEX_OPENAI_CATALOG_URL,
            params={"client_version": version},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        ),
        timeout,
    )
    catalog: Final = CodexStockCatalog.model_validate_json(response.raise_for_status().content)
    return MappingProxyType({model.slug: _without_instructions_copy(model) for model in catalog.models})


@dataclass(frozen=True, slots=True)
class _Kept(Generic[_Value]):
    value: _Value
    refresh_at: float


class _FetchBudget:
    def __init__(self, clock: Callable[[], float], per_minute: int) -> None:
        self._clock: Final = clock
        self._per_minute: Final = per_minute
        self._starts: tuple[float, ...] = ()

    def take(self) -> bool:
        now: Final = self._clock()
        recent: Final = tuple(start for start in self._starts if now - start < 60)
        allowed: Final = len(recent) < self._per_minute
        self._starts = (*recent, now) if allowed else recent
        return allowed


class _FetchCache(Generic[_Key, _Value]):
    """Fetched values per key. A value is served until `refresh_after` seconds pass, then served once more while
    one background fetch replaces it; a failed fetch is remembered for `failure_ttl` seconds, the old value staying
    served meanwhile when there is one. Requests for a key being fetched wait on that fetch, a fetch the budget
    refuses counts as failed without being remembered, and only the `max_kept` most recently fetched values and
    the `max_failures` most recent failures are kept, apart, so keys that fail never push out fetched ones."""

    def __init__(
        self,
        *,
        clock: Callable[[], float],
        budget: _FetchBudget,
        refresh_after: float,
        failure_ttl: float,
        max_kept: int,
        max_failures: int,
    ) -> None:
        self._clock: Final = clock
        self._budget: Final = budget
        self._refresh_after: Final = refresh_after
        self._failure_ttl: Final = failure_ttl
        self._max_kept: Final = max_kept
        self._max_failures: Final = max_failures
        self._kept: Mapping[_Key, _Kept[_Value]] = MappingProxyType({})
        self._failed_until: Mapping[_Key, float] = MappingProxyType({})
        self._in_flight: Mapping[_Key, asyncio.Future[_Value | None]] = MappingProxyType({})

    async def get(self, key: _Key, fetch: Callable[[], Awaitable[_Value | None]]) -> _Value | None:
        now: Final = self._clock()
        kept: Final = self._kept.get(key)
        if kept is not None and now < kept.refresh_at:
            return kept.value
        if kept is None and now < self._failed_until.get(key, float("-inf")):
            return None
        pending: Final = self._in_flight.get(key)
        fetching: Final = pending if pending is not None else self._start(key, fetch)
        if kept is not None:
            return kept.value
        return None if fetching is None else await asyncio.shield(fetching)

    def _start(self, key: _Key, fetch: Callable[[], Awaitable[_Value | None]]) -> asyncio.Future[_Value | None] | None:
        if not self._budget.take():
            return None
        started: Final = asyncio.ensure_future(self._fetch_and_keep(key, fetch))
        self._in_flight = MappingProxyType({**self._in_flight, key: started})
        return started

    async def _fetch_and_keep(self, key: _Key, fetch: Callable[[], Awaitable[_Value | None]]) -> _Value | None:
        try:
            fetched: Final = await fetch()
        finally:
            self._in_flight = MappingProxyType({held: task for held, task in self._in_flight.items() if held != key})
        now: Final = self._clock()
        if fetched is not None:
            self._kept = _latest(self._kept, key, _Kept(fetched, now + self._refresh_after), self._max_kept)
            return fetched
        kept: Final = self._kept.get(key)
        if kept is not None:
            self._kept = _latest(self._kept, key, _Kept(kept.value, now + self._failure_ttl), self._max_kept)
            return kept.value
        self._failed_until = _latest(self._failed_until, key, now + self._failure_ttl, self._max_failures)
        return None


class CodexCatalogSource:
    """Codex's catalog per release: the release's own from GitHub, else the bundled one, with OpenAI's live
    entries for the caller's OpenAI key laid over it for the models OpenAI serves.

    A release's catalog is kept for good, OpenAI's for `openai_refresh` seconds per release and key, and a failed
    fetch of either is remembered for `failure_ttl` seconds, so a blocked egress costs one timeout per worker per
    version per hour. OpenAI is asked only once GitHub has the release, since OpenAI answers any version, so a
    caller cycling made-up versions never pushes a real release's OpenAI catalog out. A worker starts at most
    `fetches_per_minute` fetches, serving what it already has past that, so those versions cannot turn every
    request into upstream requests either."""

    def __init__(
        self,
        client: Callable[[], CodexCatalogClient],
        *,
        offline: Callable[[], bool] = is_offline_mode,
        clock: Callable[[], float] = time.monotonic,
        timeout: float = CODEX_FETCH_TIMEOUT_SECONDS,
        failure_ttl: float = CODEX_FETCH_FAILURE_TTL_SECONDS,
        openai_refresh: float = CODEX_OPENAI_REFRESH_SECONDS,
        max_versions: int = CODEX_CACHED_VERSIONS,
        max_failures: int = CODEX_REMEMBERED_FAILURES,
        fetches_per_minute: int = CODEX_FETCHES_PER_MINUTE,
    ) -> None:
        self._client: Final = client
        self._offline: Final = offline
        self._timeout: Final = timeout
        self._failure_ttl: Final = failure_ttl
        budget: Final = _FetchBudget(clock, fetches_per_minute)
        self._releases: Final = _FetchCache[str, CodexStock](
            clock=clock,
            budget=budget,
            refresh_after=float("inf"),
            failure_ttl=failure_ttl,
            max_kept=max_versions,
            max_failures=max_failures,
        )
        self._openai: Final = _FetchCache[tuple[str, str], Mapping[str, CodexStockModel]](
            clock=clock,
            budget=budget,
            refresh_after=openai_refresh,
            failure_ttl=failure_ttl,
            max_kept=max_versions,
            max_failures=max_failures,
        )

    async def stock(self, client_version: str, openai: CodexOpenAIRoute | None = None) -> CodexStock:
        if self._offline() or _RELEASE_VERSION.fullmatch(client_version) is None:
            return bundled_codex_stock()
        release: Final = await self._releases.get(client_version, lambda: self._fetch_release(client_version))
        if release is None:
            return bundled_codex_stock()
        if openai is None:
            return release
        live: Final = await self._openai_models(client_version, openai.api_key)
        if live is None:
            return release
        over_release: Final = MappingProxyType({**release.models, **live})
        return CodexStock(
            models=release.models,
            instructions=release.instructions,
            models_by_id=MappingProxyType(dict.fromkeys(openai.model_ids, over_release)),
        )

    async def _openai_models(self, version: str, api_key: str) -> Mapping[str, CodexStockModel] | None:
        key_id: Final = hashlib.sha256(api_key.encode()).hexdigest()
        return await self._openai.get((version, key_id), lambda: self._fetch_openai(version, api_key))

    async def _fetch_release(self, version: str) -> CodexStock | None:
        try:
            return await _release_stock(self._client(), version, self._timeout)
        except Exception as e:  # noqa: BLE001  # a failed best-effort fetch must never fail the model listing
            verbose_proxy_logger.warning(
                "Codex %s's model catalog could not be fetched from GitHub (%r), serving the catalog bundled "
                "with LiteLLM (%s) for that version for the next %d seconds",
                version,
                e,
                CODEX_BUNDLED_MODELS_PATH.name,
                self._failure_ttl,
            )
            return None

    async def _fetch_openai(self, version: str, api_key: str) -> Mapping[str, CodexStockModel] | None:
        try:
            return await _openai_models(self._client(), version, api_key, self._timeout)
        except Exception as e:  # noqa: BLE001  # a failed best-effort fetch must never fail the model listing
            verbose_proxy_logger.warning(
                "Codex %s's model catalog could not be fetched from OpenAI (%s), serving the release's own "
                "catalog for that version and key for the next %d seconds",
                version,
                type(e).__name__,
                self._failure_ttl,
            )
            return None


def _latest(stored: Mapping[_Key, _Value], key: _Key, value: _Value, limit: int) -> Mapping[_Key, _Value]:
    others: Final = tuple((held, kept) for held, kept in stored.items() if held != key)
    return MappingProxyType(dict((*others[max(0, len(others) - limit + 1) :], (key, value))))


def _is_openai_host(url: object) -> bool:
    if not isinstance(url, str):
        return False
    try:
        return urlparse(url).hostname == OPENAI_API_HOST
    except ValueError:
        return False


def _sends_to_openai(bases: Sequence[object]) -> bool:
    named: Final = tuple(filter(None, bases))
    if named:
        return all(map(_is_openai_host, named))
    fallback: Final = litellm.api_base or get_secret_str("OPENAI_BASE_URL") or get_secret_str("OPENAI_API_BASE")
    return not fallback or _is_openai_host(fallback)


def _call_provider(params: Mapping[str, object]) -> str | None:
    model: Final = params.get("model")
    custom: Final = params.get("custom_llm_provider")
    if not isinstance(model, str):
        return None
    try:
        return get_llm_provider(model=model, custom_llm_provider=custom if isinstance(custom, str) else None)[1]
    except BadRequestError:
        return None


def _resolved_key(api_key: object) -> str | None:
    if not isinstance(api_key, str) or not api_key:
        return litellm.api_key or litellm.openai_key or get_secret_str("OPENAI_API_KEY") or None
    return None if api_key.startswith("oidc/") else api_key


def _deployment_openai_key(deployment: DeploymentTypedDict) -> str | None:
    params: Final = MappingProxyType[str, object](deployment["litellm_params"])
    credential_name: Final = params.get("litellm_credential_name")
    credential: Final[Mapping[str, object]] = (
        CredentialAccessor.get_credential_values(credential_name)
        if isinstance(credential_name, str) and credential_name
        else MappingProxyType({})
    )
    effective: Final = MappingProxyType({**credential, **params})
    if (
        effective.get("use_litellm_proxy") is True
        or _call_provider(effective) != "openai"
        or not _sends_to_openai(tuple(effective.get(name) for name in _BASE_PARAMS))
    ):
        return None
    key: Final = _resolved_key(effective.get("api_key"))
    return None if key is None or key.startswith(_FEDRAMP_KEY_PREFIXES) else key


def _openai_keys(deployments: Iterable[DeploymentTypedDict]) -> tuple[str, ...]:
    keys: Final = tuple(map(_deployment_openai_key, deployments))
    sent: Final = tuple(filter(None, keys))
    return sent if len(sent) == len(keys) else ()


def codex_catalog_openai_route(
    llm_router: Router | None, entries: Sequence[tuple[str, str]], team_id: str | None
) -> CodexOpenAIRoute | None:
    """The listed ids whose every deployment sends OpenAI a key, read the way the call path reads it, with the
    first such deployment's key. One deployment sending elsewhere keeps its id off OpenAI's entries, since a request
    to the id can route to it.

    A deployment whose requests go anywhere but api.openai.com (its or its credential's `api_base` or `base_url`,
    the global ones the OpenAI handler falls back to, a LiteLLM proxy in between) sends none, and neither does a
    FedRAMP key, which Codex sends to gov.chatgpt.com instead of OpenAI's commercial catalog."""
    if llm_router is None:
        return None
    registry: Final = llm_router.registry()
    keys_by_id: Final = tuple(
        (public_id, _openai_keys(registry.deployments(lookup_id, source="all", team_id=team_id)))
        for public_id, lookup_id in entries
    )
    served: Final = tuple((public_id, keys) for public_id, keys in keys_by_id if keys)
    if not served:
        return None
    return CodexOpenAIRoute(api_key=served[0][1][0], model_ids=frozenset(public_id for public_id, _ in served))


def _default_client() -> CodexCatalogClient:
    return get_async_httpx_client(llm_provider=httpxSpecialProvider.CodexModelCatalog)


codex_catalog_source: Final = CodexCatalogSource(_default_client)
