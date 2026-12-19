"""Codex's own catalog for the Codex release asking for `/v1/models`.

The proxy reads the two catalog files at the release's public tag on GitHub, and falls back to the copy bundled
with LiteLLM when that fetch fails, the release has no tag (dev builds report 0.0.0) or ``LITELLM_OFFLINE_MODE``
is on. Unless GitHub answers that the release has no tag or ``LITELLM_DISABLE_CODEX_OPENAI_CATALOG`` is on, each
listed model whose every deployment sends its requests to OpenAI itself also takes OpenAI's Codex catalog, the one
Codex reads, asked with that model's own key and laid over the release's, so models OpenAI adds between Codex
releases are described the way Codex knows them.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import time
from collections.abc import Awaitable, Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from functools import cache
from http import HTTPStatus
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Generic, Protocol, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import ConfigDict

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.get_llm_provider_logic import (
    declared_provider,
    resolve_model_and_provider_for_metadata,
)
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
    codex_drivable_entries,
)
from litellm.router_api import RoutingContext
from litellm.secret_managers.main import get_secret_bool, get_secret_str
from litellm.types.llms.base_model import LiteLLMBaseModel
from litellm.types.llms.custom_http import httpxSpecialProvider

if TYPE_CHECKING:
    from litellm.router import Router
    from litellm.types.proxy.model_listing import ModelInfoResponse
    from litellm.types.router import DeploymentTypedDict

CODEX_RELEASE_FILE_URL: Final = (
    "https://raw.githubusercontent.com/openai/codex/rust-v{version}/codex-rs/models-manager/{file}"
)
CODEX_OPENAI_CATALOG_URL: Final = "https://chatgpt.com/backend-api/codex/models"
CODEX_CATALOG_RESPONSE_DEADLINE_SECONDS: Final = 3.0
CODEX_RELEASE_MIN_WAIT_SECONDS: Final = 2.0
CODEX_FETCH_TIMEOUT_SECONDS: Final = 10.0
CODEX_FETCH_FAILURE_TTL_SECONDS: Final = 3600.0
CODEX_OPENAI_REFRESH_SECONDS: Final = 3600.0
CODEX_CACHED_VERSIONS: Final = 8
CODEX_CACHED_OPENAI_CATALOGS: Final = 8
CODEX_REMEMBERED_OPENAI_KEYS: Final = 256
CODEX_REMEMBERED_FAILURES: Final = 256
CODEX_FETCHES_PER_MINUTE: Final = 6

OPENAI_API_HOST: Final = "api.openai.com"
_FEDRAMP_KEY_PREFIXES: Final = ("sk-proj-fedramp-", "sk-svcacct-fedramp-")
_BASE_PARAMS: Final = ("api_base", "base_url")
_RELEASE_VERSION: Final = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.]+)?")
_NO_KEYS: Final = MappingProxyType[str, str]({})


@dataclass(frozen=True, slots=True)
class CodexStock:
    """`models_by_id` holds the catalog a listed id takes instead of `models`."""

    models: Mapping[str, CodexStockModel]
    instructions: str
    models_by_id: Mapping[str, Mapping[str, CodexStockModel]] = field(
        default_factory=lambda: MappingProxyType[str, Mapping[str, CodexStockModel]]({})
    )


class _Miss(Enum):
    FAILED = "failed"
    UNTAGGED = "untagged"
    PENDING = "pending"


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


def is_codex_openai_catalog_disabled() -> bool:
    return os.getenv("LITELLM_DISABLE_CODEX_OPENAI_CATALOG", "").strip().lower() == "true"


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


def _is_untagged(error: Exception) -> bool:
    return isinstance(error, httpx.HTTPStatusError) and error.response.status_code == HTTPStatus.NOT_FOUND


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


async def _openai_catalog_body(client: CodexCatalogClient, version: str, api_key: str, timeout: float) -> bytes:
    response: Final = await asyncio.wait_for(
        client.get(
            CODEX_OPENAI_CATALOG_URL,
            params={"client_version": version},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        ),
        timeout,
    )
    return response.raise_for_status().content


def _openai_models(body: bytes) -> Mapping[str, CodexStockModel]:
    catalog: Final = CodexStockCatalog.model_validate_json(body)
    return MappingProxyType({model.slug: _without_instructions_copy(model) for model in catalog.models})


@dataclass(frozen=True, slots=True)
class _Kept(Generic[_Value]):
    value: _Value
    refresh_at: float


@dataclass(frozen=True, slots=True)
class _Failed:
    miss: _Miss
    until: float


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
    served meanwhile when there is one. Requests for a key being fetched wait on that fetch until their deadline,
    a fetch the budget refuses counts as failed without being remembered, and only the `max_kept` most recently
    fetched values and the `max_failures` most recent failures are kept, apart, so keys that fail never push out
    fetched ones."""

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
        self._failed: Mapping[_Key, _Failed] = MappingProxyType({})
        self._in_flight: Mapping[_Key, asyncio.Future[_Value | _Miss]] = MappingProxyType({})

    async def get(self, key: _Key, fetch: Callable[[], Awaitable[_Value | _Miss]], deadline: float) -> _Value | _Miss:
        now: Final = self._clock()
        kept: Final = self._kept.get(key)
        if kept is not None and now < kept.refresh_at:
            return kept.value
        failed: Final = self._failed.get(key)
        if kept is None and failed is not None and now < failed.until:
            return failed.miss
        pending: Final = self._in_flight.get(key)
        fetching: Final = pending if pending is not None else self._start(key, fetch)
        if kept is not None:
            return kept.value
        if fetching is None:
            return _Miss.FAILED
        done, _ = await asyncio.wait((fetching,), timeout=max(0.0, deadline - asyncio.get_running_loop().time()))
        return fetching.result() if done else _Miss.PENDING

    def forget(self, key: _Key) -> None:
        self._kept = MappingProxyType({held: kept for held, kept in self._kept.items() if held != key})

    def _start(
        self, key: _Key, fetch: Callable[[], Awaitable[_Value | _Miss]]
    ) -> asyncio.Future[_Value | _Miss] | None:
        if not self._budget.take():
            return None
        started: Final = asyncio.ensure_future(self._fetch_and_keep(key, fetch))
        self._in_flight = MappingProxyType({**self._in_flight, key: started})
        return started

    async def _fetch_and_keep(self, key: _Key, fetch: Callable[[], Awaitable[_Value | _Miss]]) -> _Value | _Miss:
        try:
            fetched: Final = await fetch()
        finally:
            self._in_flight = MappingProxyType({held: task for held, task in self._in_flight.items() if held != key})
        now: Final = self._clock()
        if not isinstance(fetched, _Miss):
            self._kept = _latest(self._kept, key, _Kept(fetched, now + self._refresh_after), self._max_kept)
            return fetched
        kept: Final = self._kept.get(key)
        if kept is not None:
            self._kept = _latest(self._kept, key, _Kept(kept.value, now + self._failure_ttl), self._max_kept)
            return kept.value
        self._failed = _latest(self._failed, key, _Failed(fetched, now + self._failure_ttl), self._max_failures)
        return fetched


class CodexCatalogSource:
    """Codex's catalog per release: the release's own from GitHub, else the bundled one, with OpenAI's live
    entries laid over it for each listed model OpenAI serves, asked with that model's own key.

    A release's catalog is kept for good, OpenAI's for `openai_refresh` seconds per release and key, and a failed
    fetch of either is remembered for `failure_ttl` seconds, so a blocked egress costs one timeout per worker per
    version per hour. Keys whose catalogs match share one copy, so `max_openai_catalogs` bounds memory while up to
    `max_openai_keys` release and key pairs stay cached. OpenAI is not asked for a version GitHub has no tag for,
    since OpenAI answers any version, so a caller cycling made-up versions never pushes a real release's OpenAI
    catalog out. A worker starts at most `fetches_per_minute` fetches from GitHub and as many from OpenAI, serving
    what it already has past that. A listing waits for OpenAI until `deadline` seconds after it began, since Codex
    gives up on its catalog after five, and for GitHub until then or `release_min_wait` seconds after asking it,
    whichever is later, so a listing whose own work ran long still gets the release's catalog. What has not arrived
    by then finishes into the cache."""

    def __init__(
        self,
        client: Callable[[], CodexCatalogClient],
        *,
        offline: Callable[[], bool] = is_offline_mode,
        openai_disabled: Callable[[], bool] = is_codex_openai_catalog_disabled,
        clock: Callable[[], float] = time.monotonic,
        deadline: float = CODEX_CATALOG_RESPONSE_DEADLINE_SECONDS,
        release_min_wait: float = CODEX_RELEASE_MIN_WAIT_SECONDS,
        timeout: float = CODEX_FETCH_TIMEOUT_SECONDS,
        failure_ttl: float = CODEX_FETCH_FAILURE_TTL_SECONDS,
        openai_refresh: float = CODEX_OPENAI_REFRESH_SECONDS,
        max_versions: int = CODEX_CACHED_VERSIONS,
        max_openai_catalogs: int = CODEX_CACHED_OPENAI_CATALOGS,
        max_openai_keys: int = CODEX_REMEMBERED_OPENAI_KEYS,
        max_failures: int = CODEX_REMEMBERED_FAILURES,
        fetches_per_minute: int = CODEX_FETCHES_PER_MINUTE,
    ) -> None:
        self._client: Final = client
        self._offline: Final = offline
        self._openai_disabled: Final = openai_disabled
        self._deadline: Final = deadline
        self._release_min_wait: Final = release_min_wait
        self._timeout: Final = timeout
        self._failure_ttl: Final = failure_ttl
        self._max_openai_catalogs: Final = max_openai_catalogs
        self._releases: Final = _FetchCache[str, CodexStock](
            clock=clock,
            budget=_FetchBudget(clock, fetches_per_minute),
            refresh_after=float("inf"),
            failure_ttl=failure_ttl,
            max_kept=max_versions,
            max_failures=max_failures,
        )
        self._openai_digests: Final = _FetchCache[tuple[str, str], str](
            clock=clock,
            budget=_FetchBudget(clock, fetches_per_minute),
            refresh_after=openai_refresh,
            failure_ttl=failure_ttl,
            max_kept=max_openai_keys,
            max_failures=max_failures,
        )
        self._openai_catalogs: Mapping[str, Mapping[str, CodexStockModel]] = MappingProxyType({})
        self._finishing: frozenset[asyncio.Future[CodexStock | None]] = frozenset()

    async def listing_stock(
        self,
        client_version: str,
        llm_router: Router | None,
        rows: Sequence[ModelInfoResponse],
        entries: Sequence[tuple[str, str]],
        team_id: str | None,
        *,
        started: float,
    ) -> CodexStock:
        """`stock` for a listing of `rows` that began at event loop time `started`, asking OpenAI with the keys of
        the models Codex lists, which are read only when OpenAI is asked and while GitHub answers."""
        if not self._fetches(client_version) or self._openai_disabled():
            return await self.stock(client_version, started=started)
        reading: Final = asyncio.ensure_future(
            asyncio.to_thread(codex_catalog_openai_keys, llm_router, codex_drivable_entries(rows, entries), team_id)
        )
        return await self._serve(client_version, reading, started)

    async def stock(
        self, client_version: str, openai_keys: Mapping[str, str] = _NO_KEYS, *, started: float | None = None
    ) -> CodexStock:
        """`openai_keys` maps each listed id OpenAI serves to the key its deployments send, and OpenAI's wait counts
        from event loop time `started`, now when None."""
        if not self._fetches(client_version):
            return bundled_codex_stock()
        return await self._serve(
            client_version,
            _known(openai_keys),
            asyncio.get_running_loop().time() if started is None else started,
        )

    def _fetches(self, client_version: str) -> bool:
        return not self._offline() and _RELEASE_VERSION.fullmatch(client_version) is not None

    async def _serve(self, version: str, openai_keys: asyncio.Future[Mapping[str, str]], started: float) -> CodexStock:
        now: Final = asyncio.get_running_loop().time()
        openai_by: Final = started + self._deadline
        served: Final = await self._stock_by(
            version, openai_keys, max(openai_by, now + self._release_min_wait), openai_by
        )
        if served is None or not openai_keys.done():
            self._finish_later(version, openai_keys, now + 2 * self._timeout)
        return bundled_codex_stock() if served is None else served

    async def _stock_by(
        self, version: str, openai_keys: asyncio.Future[Mapping[str, str]], release_by: float, openai_by: float
    ) -> CodexStock | None:
        release: Final = await self._releases.get(version, lambda: self._fetch_release(version), release_by)
        match release:
            case _Miss.PENDING:
                return None
            case _Miss.UNTAGGED:
                return bundled_codex_stock()
            case _Miss.FAILED:
                return await self._with_openai(bundled_codex_stock(), version, openai_keys, openai_by)
            case CodexStock():
                return await self._with_openai(release, version, openai_keys, openai_by)

    def _finish_later(self, version: str, openai_keys: asyncio.Future[Mapping[str, str]], deadline: float) -> None:
        finishing: Final = asyncio.ensure_future(self._stock_by(version, openai_keys, deadline, deadline))
        self._finishing = frozenset({*self._finishing, finishing})
        finishing.add_done_callback(self._finished)

    def _finished(self, finishing: asyncio.Future[CodexStock | None]) -> None:
        self._finishing = self._finishing - {finishing}

    async def _with_openai(
        self, served: CodexStock, version: str, openai_keys: asyncio.Future[Mapping[str, str]], deadline: float
    ) -> CodexStock:
        if self._openai_disabled():
            return served
        read, _ = await asyncio.wait((openai_keys,), timeout=max(0.0, deadline - asyncio.get_running_loop().time()))
        keys_by_id: Final = openai_keys.result() if read else _NO_KEYS
        if not keys_by_id:
            return served
        keys: Final = tuple(dict.fromkeys(keys_by_id.values()))
        live: Final = await asyncio.gather(*(self._openai_models(version, key, deadline) for key in keys))
        over_served: Final = {
            key: MappingProxyType({**served.models, **models})
            for key, models in zip(keys, live, strict=True)
            if models is not None
        }
        return CodexStock(
            models=served.models,
            instructions=served.instructions,
            models_by_id=MappingProxyType(
                {model_id: over_served[key] for model_id, key in keys_by_id.items() if key in over_served}
            ),
        )

    async def _openai_models(self, version: str, api_key: str, deadline: float) -> Mapping[str, CodexStockModel] | None:
        pair: Final = (version, hashlib.sha256(api_key.encode()).hexdigest())
        digest: Final = await self._openai_digests.get(pair, lambda: self._fetch_openai(version, api_key), deadline)
        if isinstance(digest, _Miss):
            return None
        kept: Final = self._openai_catalogs.get(digest)
        if kept is not None:
            return kept
        self._openai_digests.forget(pair)
        refetched: Final = await self._openai_digests.get(pair, lambda: self._fetch_openai(version, api_key), deadline)
        return None if isinstance(refetched, _Miss) else self._openai_catalogs.get(refetched)

    async def _fetch_release(self, version: str) -> CodexStock | _Miss:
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
            return _Miss.UNTAGGED if _is_untagged(e) else _Miss.FAILED

    async def _fetch_openai(self, version: str, api_key: str) -> str | _Miss:
        try:
            body: Final = await _openai_catalog_body(self._client(), version, api_key, self._timeout)
            digest: Final = hashlib.sha256(body).hexdigest()
            known: Final = self._openai_catalogs.get(digest)
            models: Final = _openai_models(body) if known is None else known
        except Exception as e:  # noqa: BLE001  # a failed best-effort fetch must never fail the model listing
            verbose_proxy_logger.warning(
                "Codex %s's model catalog could not be fetched from OpenAI (%s), serving the release's own "
                "catalog for that version and key for the next %d seconds",
                version,
                type(e).__name__,
                self._failure_ttl,
            )
            return _Miss.FAILED
        self._openai_catalogs = _latest(self._openai_catalogs, digest, models, self._max_openai_catalogs)
        return digest


def _known(openai_keys: Mapping[str, str]) -> asyncio.Future[Mapping[str, str]]:
    known: Final[asyncio.Future[Mapping[str, str]]] = asyncio.get_running_loop().create_future()
    known.set_result(openai_keys)
    return known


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


def _global_openai_base() -> str | None:
    return litellm.api_base or get_secret_str("OPENAI_BASE_URL") or get_secret_str("OPENAI_API_BASE")


def _global_openai_key() -> str | None:
    return litellm.api_key or litellm.openai_key or get_secret_str("OPENAI_API_KEY") or None


def _proxied_by_default() -> bool:
    return litellm.use_litellm_proxy is True or get_secret_bool("USE_LITELLM_PROXY") is True


@dataclass(frozen=True, slots=True)
class _GlobalOpenAISettings:
    """The base and key the OpenAI handler falls back to and whether every call goes to a LiteLLM proxy instead,
    each read at most once per listing, since a secret manager answers every read."""

    base: Callable[[], str | None] = field(default_factory=lambda: cache(_global_openai_base))
    key: Callable[[], str | None] = field(default_factory=lambda: cache(_global_openai_key))
    proxied: Callable[[], bool] = field(default_factory=lambda: cache(_proxied_by_default))


def _sends_to_openai(bases: Sequence[object], global_base: Callable[[], str | None]) -> bool:
    named: Final = tuple(filter(None, bases))
    if named:
        return all(map(_is_openai_host, named))
    fallback: Final = global_base()
    return not fallback or _is_openai_host(fallback)


def _calls_openai(params: Mapping[str, object], proxied: Callable[[], bool]) -> bool:
    model: Final = params.get("model")
    custom: Final = params.get("custom_llm_provider")
    if not isinstance(model, str) or params.get("use_litellm_proxy") is True or proxied():
        return False
    named: Final = custom if isinstance(custom, str) else None
    if declared_provider(model, named) == "openai" and declared_provider(model) in (None, "openai"):
        return True
    try:
        return resolve_model_and_provider_for_metadata(model, named)[1] == "openai"
    except BadRequestError:
        return False


def _resolved_key(api_key: object, global_key: Callable[[], str | None]) -> str | None:
    if not isinstance(api_key, str) or not api_key:
        return global_key()
    return None if api_key.startswith("oidc/") else api_key


def _deployment_openai_key(
    deployment: DeploymentTypedDict, defaults: Mapping[str, object], global_settings: _GlobalOpenAISettings
) -> str | None:
    own: Final = MappingProxyType[str, object](deployment["litellm_params"])
    params: Final = MappingProxyType({**own, **defaults, "model": own.get("model")})
    credential_name: Final = params.get("litellm_credential_name")
    credential: Final[Mapping[str, object]] = (
        CredentialAccessor.get_credential_values(credential_name)
        if isinstance(credential_name, str) and credential_name
        else MappingProxyType({})
    )
    effective: Final = MappingProxyType({**credential, **params})
    if not _calls_openai(effective, global_settings.proxied) or not _sends_to_openai(
        tuple(effective.get(name) for name in _BASE_PARAMS), global_settings.base
    ):
        return None
    key: Final = _resolved_key(effective.get("api_key"), global_settings.key)
    return None if key is None or key.startswith(_FEDRAMP_KEY_PREFIXES) else key


def _openai_keys(
    deployments: Iterable[DeploymentTypedDict], defaults: Mapping[str, object], global_settings: _GlobalOpenAISettings
) -> tuple[str, ...]:
    keys: Final = tuple(_deployment_openai_key(deployment, defaults, global_settings) for deployment in deployments)
    sent: Final = tuple(filter(None, keys))
    return sent if len(sent) == len(keys) else ()


def codex_catalog_openai_keys(
    llm_router: Router | None, entries: Sequence[tuple[str, str]], team_id: str | None
) -> Mapping[str, str]:
    """The listed ids whose every deployment sends OpenAI a key, each with its first deployment's key, read the way
    the call path reads them: through an alias or a wildcard route, then the key, with the router's
    `default_litellm_params` over the deployment's own. One deployment sending elsewhere keeps its id off OpenAI's
    entries, since a request to the id can route to it.

    A deployment whose requests go anywhere but api.openai.com (its or its credential's `api_base` or `base_url`,
    the global ones the OpenAI handler falls back to, a LiteLLM proxy in between) sends none, and neither does a
    FedRAMP key, which Codex sends to gov.chatgpt.com instead of OpenAI's commercial catalog."""
    if llm_router is None:
        return _NO_KEYS
    registry: Final = llm_router.registry()
    defaults: Final = RoutingContext(llm_router).default_litellm_params()
    global_settings: Final = _GlobalOpenAISettings()
    keys_by_id: Final = (
        (
            public_id,
            _openai_keys(
                registry.deployments(lookup_id, source="group", team_id=team_id) or (), defaults, global_settings
            ),
        )
        for public_id, lookup_id in entries
    )
    return MappingProxyType({public_id: keys[0] for public_id, keys in keys_by_id if keys})


def _default_client() -> CodexCatalogClient:
    return get_async_httpx_client(llm_provider=httpxSpecialProvider.CodexModelCatalog)


codex_catalog_source: Final = CodexCatalogSource(_default_client)
