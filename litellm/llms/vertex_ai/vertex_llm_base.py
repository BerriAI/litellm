"""
Base Vertex, Google AI Studio LLM Class

Handles Authentication and generating request urls for Vertex AI and Google AI Studio
"""

import asyncio
import functools
import json
import os
import re
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypeVar
from urllib.parse import urlparse

import litellm
from litellm._logging import verbose_logger
from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES, VertexPartnerProvider

from .common_utils import (
    all_gemini_url_modes,
    containing_multi_region,
    get_gemini_url,
    get_vertex_base_model_name,
    get_vertex_base_url,
    get_vertex_url,
)
from .credentials_source import (
    VertexCredentialsJson,
    build_vertex_credentials,
    load_vertex_credentials_source,
    raise_vertex_credentials_failure,
    vertex_credentials_file_version,
)


def graft_default_vertex_path(api_base: str, default_url: str) -> str:
    parsed_api_base: Final = urlparse(api_base)
    default_segments: Final = urlparse(default_url).path.lstrip("/").split("/")
    graft_segments: Final = default_segments[1:] if default_segments[0] in ("v1", "v1beta1") else default_segments
    grafted_path: Final = parsed_api_base.path.rstrip("/") + "/" + "/".join(graft_segments)
    return parsed_api_base._replace(path=grafted_path).geturl()


_graft_default_vertex_path = graft_default_vertex_path


_PUBLISHER_MODEL_LOCATION: Final = re.compile(r".*/projects/[^/]+/locations/[^/]+(?=/publishers/[^/]+/models/[^/]+/?$)")


@dataclass(frozen=True, slots=True)
class PublisherModelLocation:
    parent_url: str
    project: str
    location: str
    model: str


def publisher_model_location(api_base: str) -> PublisherModelLocation | None:
    match: Final = _PUBLISHER_MODEL_LOCATION.match(api_base)
    if match is None:
        return None
    _, _, project, _, location = match.group().rsplit("/", 4)
    return PublisherModelLocation(
        parent_url=match.group(),
        project=project,
        location=location,
        model=api_base.rstrip("/").rsplit("/", 1)[-1],
    )


GOOGLE_IMPORT_ERROR_MESSAGE: Final = (
    "Google Cloud SDK not found. Install it with: pip install 'litellm[google]' or pip install google-cloud-aiplatform"
)


class GoogleProjectNotResolvedError(ValueError):
    def __init__(self, message: str = "Could not resolve project_id") -> None:
        super().__init__(message)


if TYPE_CHECKING:
    from google.auth.credentials import Credentials as GoogleCredentialsObject
    from google.auth.credentials import TokenState
else:
    GoogleCredentialsObject = Any


class _VertexCredentialsObject(Protocol):
    """Structural view of the google-auth credentials handle that this class caches and refreshes."""

    @property
    def token(self) -> object: ...

    @property
    def quota_project_id(self) -> str | None: ...

    @property
    def expired(self) -> object: ...

    def refresh(self, request: object) -> None: ...


_VertexCredentialCacheKey = tuple[str | None, str | None]
_HeaderValue = TypeVar("_HeaderValue")
_KEY_FILE_VERSION_SEPARATOR: Final = "\0"


def _credential_cache_identity(credentials: VERTEX_CREDENTIALS_TYPES | None) -> str | None:
    if isinstance(credentials, dict):
        return json.dumps(credentials)
    key_file: Final = credentials if credentials is not None else os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    version: Final = None if key_file is None else vertex_credentials_file_version(key_file)
    if version is None:
        return credentials
    return f"{credentials or ''}{_KEY_FILE_VERSION_SEPARATOR}{version}"


def _is_other_version_of_key_file(
    candidate: _VertexCredentialCacheKey, credential_cache_key: _VertexCredentialCacheKey
) -> bool:
    candidate_identity, candidate_project_id = candidate
    identity, project_id = credential_cache_key
    if candidate_identity is None or identity is None or candidate_identity == identity:
        return False
    key_file, separator, _ = candidate_identity.partition(_KEY_FILE_VERSION_SEPARATOR)
    return (
        bool(separator)
        and candidate_project_id == project_id
        and key_file == identity.partition(_KEY_FILE_VERSION_SEPARATOR)[0]
    )


@functools.lru_cache(maxsize=64)
def _log_served_from_multi_region(model: str, vertex_region: str, multi_region: str) -> None:
    verbose_logger.warning(
        "Vertex AI model '%s' has no '%s' endpoint, so it is served from the '%s' multi-region.",
        model,
        vertex_region,
        multi_region,
    )


@dataclass(slots=True)
class _AsyncRefreshLoopState:
    # Per-credential-key asyncio.Lock for single-flight async refresh.
    # Uses a regular dict (not WeakValueDictionary) with explicit refcounts so
    # lock identity stays stable across concurrent callers while remaining bounded.
    locks: dict[_VertexCredentialCacheKey, asyncio.Lock]  # mutable-ok: per-loop lock registry shared across VertexBase
    refcounts: dict[_VertexCredentialCacheKey, int]  # mutable-ok: refcounts for per-loop lock pruning
    background_tasks: dict[_VertexCredentialCacheKey, asyncio.Task[None]]  # mutable-ok: tracks active background tasks


class _SharedVertexCredentialCache:
    """Process-wide Vertex credential cache, sync flights, and per-loop async state."""

    def __init__(self) -> None:
        self.credentials_project_mapping: OrderedDict[
            _VertexCredentialCacheKey,
            tuple[_VertexCredentialsObject, str | None],
        ] = OrderedDict()
        self.credentials_cache_lock: Final = threading.RLock()
        self.sync_token_flights: weakref.WeakValueDictionary[_VertexCredentialCacheKey, Future[tuple[str, str]]] = (
            weakref.WeakValueDictionary()
        )
        self.credential_refresh_locks: weakref.WeakKeyDictionary[_VertexCredentialsObject, threading.RLock] = (
            weakref.WeakKeyDictionary()
        )
        self.unkeyable_credentials_refresh_lock: Final = threading.RLock()
        # Async primitives (asyncio.Lock / Task) must remain scoped to the running loop.
        self.async_loop_states: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _AsyncRefreshLoopState] = (
            weakref.WeakKeyDictionary()
        )
        self.default_async_state = _AsyncRefreshLoopState({}, {}, {})

    def get_async_loop_state(self) -> _AsyncRefreshLoopState:
        try:
            loop: Final = asyncio.get_running_loop()
        except RuntimeError:
            return self.default_async_state
        with self.credentials_cache_lock:
            existing: Final = self.async_loop_states.get(loop)
            if existing is not None:
                return existing
            created: Final = _AsyncRefreshLoopState({}, {}, {})
            self.async_loop_states[loop] = created
            return created

    def clear(self) -> None:
        with self.credentials_cache_lock:
            self.credentials_project_mapping.clear()
            self.sync_token_flights.clear()
            self.credential_refresh_locks.clear()
            self.async_loop_states.clear()
            self.default_async_state = _AsyncRefreshLoopState({}, {}, {})


_SHARED_VERTEX_CREDENTIAL_CACHE: Final = _SharedVertexCredentialCache()


class VertexBase:
    def __init__(self) -> None:
        super().__init__()
        self.access_token: str | None = None
        self.refresh_token: str | None = None
        self._credentials: GoogleCredentialsObject | None = None
        self._credentials_project_mapping = _SHARED_VERTEX_CREDENTIAL_CACHE.credentials_project_mapping
        self._credentials_cache_lock = _SHARED_VERTEX_CREDENTIAL_CACHE.credentials_cache_lock
        self.project_id: str | None = None
        self.async_handler: AsyncHTTPHandler | None = None
        self._sync_token_flights: weakref.WeakValueDictionary[_VertexCredentialCacheKey, Future[tuple[str, str]]] = (
            _SHARED_VERTEX_CREDENTIAL_CACHE.sync_token_flights
        )
        self._credential_refresh_locks: weakref.WeakKeyDictionary[_VertexCredentialsObject, threading.RLock] = (
            _SHARED_VERTEX_CREDENTIAL_CACHE.credential_refresh_locks
        )
        self._unkeyable_credentials_refresh_lock: Final = (
            _SHARED_VERTEX_CREDENTIAL_CACHE.unkeyable_credentials_refresh_lock
        )

    @classmethod
    def clear_credentials_cache(cls) -> None:
        """Clear the process-wide Vertex credential cache and coordination state."""
        _SHARED_VERTEX_CREDENTIAL_CACHE.clear()

    @property
    def _async_refresh_locks(self) -> dict[_VertexCredentialCacheKey, asyncio.Lock]:
        return _SHARED_VERTEX_CREDENTIAL_CACHE.get_async_loop_state().locks

    @property
    def _async_refresh_lock_refcounts(self) -> dict[_VertexCredentialCacheKey, int]:
        return _SHARED_VERTEX_CREDENTIAL_CACHE.get_async_loop_state().refcounts

    @property
    def _background_refresh_tasks(self) -> dict[_VertexCredentialCacheKey, asyncio.Task[None]]:
        return _SHARED_VERTEX_CREDENTIAL_CACHE.get_async_loop_state().background_tasks

    @staticmethod
    def get_vertex_region(vertex_region: str | None, model: str | None) -> str:
        import litellm

        if model is None:
            return vertex_region or "us-central1"
        # Try to get supported_regions directly from model_cost
        # Check both with and without vertex_ai/ prefix
        model_key: Final = f"vertex_ai/{model}" if not model.startswith("vertex_ai/") else model
        model_info: Final = litellm.model_cost.get(model_key, {})
        supported_regions: Final = model_info.get("supported_regions")

        if supported_regions and len(supported_regions) > 0:
            # If user didn't specify region, use the first supported region
            if vertex_region is None:
                return supported_regions[0]
            # If user specified a region not supported by this model, override it
            if vertex_region not in supported_regions:
                multi_region: Final = containing_multi_region(vertex_region)
                if multi_region in supported_regions:
                    _log_served_from_multi_region(model, vertex_region, multi_region)
                    return multi_region
                verbose_logger.warning(
                    "Vertex AI model '%s' does not support region '%s' (supported: %s). Routing to '%s'.",
                    model,
                    vertex_region,
                    supported_regions,
                    supported_regions[0],
                )
                return supported_regions[0]
            return vertex_region
        return vertex_region or "us-central1"

    def load_auth(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
    ) -> tuple[_VertexCredentialsObject | None, str]:
        if credentials is not None:
            if isinstance(credentials, str):
                source: Final = load_vertex_credentials_source(credentials)
                if not isinstance(source, VertexCredentialsJson):
                    raise_vertex_credentials_failure(source)
                json_obj: Mapping[str, object] = source.value
                creds = build_vertex_credentials(source, self._credentials_from_json)
            elif isinstance(credentials, dict):
                json_obj = credentials
                creds = self._credentials_from_json(credentials)
            else:
                raise ValueError(f"Invalid credentials type: {type(credentials)}")

            if project_id is None and json_obj.get("type") == "authorized_user":
                project_id = (
                    creds.quota_project_id
                )  # authorized user credentials don't have a project_id, only quota_project_id
            if project_id is None:
                project_id = getattr(creds, "project_id", None)
        else:
            creds, creds_project_id = self._credentials_from_default_auth(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            if project_id is None:
                project_id = creds_project_id

        self.refresh_auth(creds)

        if not project_id:
            raise GoogleProjectNotResolvedError()

        if not isinstance(project_id, str):
            raise TypeError(f"Expected project_id to be a str but got {type(project_id)}")

        return creds, project_id

    def _credentials_from_json(self, json_obj: Mapping[str, object]) -> _VertexCredentialsObject:
        # Check if the JSON object contains Workload Identity Federation configuration
        if "type" in json_obj and json_obj["type"] == "external_account":
            # If environment_id key contains "aws" value it corresponds to an AWS config file
            credential_source: Final = json_obj.get("credential_source", {})
            environment_id: Final = (
                credential_source.get("environment_id", "") if isinstance(credential_source, dict) else ""
            )
            if isinstance(environment_id, str) and "aws" in environment_id:
                # Check if explicit AWS params are in the JSON (bypasses metadata)
                from litellm.llms.vertex_ai.vertex_ai_aws_wif import (
                    VertexAIAwsWifAuth,
                )

                aws_params: Final = VertexAIAwsWifAuth.extract_aws_params(json_obj)
                if aws_params:
                    return VertexAIAwsWifAuth.credentials_from_explicit_aws(
                        json_obj,
                        aws_params=aws_params,
                        scopes=["https://www.googleapis.com/auth/cloud-platform"],
                    )
                else:
                    return self._credentials_from_identity_pool_with_aws(
                        json_obj,
                        scopes=["https://www.googleapis.com/auth/cloud-platform"],
                    )
            elif isinstance(credential_source, dict) and "executable" in credential_source:
                return self._credentials_from_pluggable(
                    json_obj,
                    scopes=["https://www.googleapis.com/auth/cloud-platform"],
                )
            else:
                return self._credentials_from_identity_pool(
                    json_obj,
                    scopes=["https://www.googleapis.com/auth/cloud-platform"],
                )
        # Check if the JSON object contains Authorized User configuration (via gcloud auth application-default login)
        elif "type" in json_obj and json_obj["type"] == "authorized_user":
            return self._credentials_from_authorized_user(
                json_obj,
                scopes=["https://www.googleapis.com/auth/cloud-platform"],
            )
        else:
            return self._credentials_from_service_account(
                json_obj,
                scopes=["https://www.googleapis.com/auth/cloud-platform"],
            )

    # Google Auth Helpers -- extracted for mocking purposes in tests
    def _credentials_from_identity_pool(
        self, json_obj: Mapping[str, object], scopes: Sequence[str]
    ) -> _VertexCredentialsObject:
        try:
            from google.auth import identity_pool
        except ImportError:
            raise ImportError(GOOGLE_IMPORT_ERROR_MESSAGE)

        creds = identity_pool.Credentials.from_info(json_obj)
        if scopes and hasattr(creds, "requires_scopes") and creds.requires_scopes:
            creds = creds.with_scopes(scopes)
        return creds

    def _credentials_from_pluggable(
        self, json_obj: Mapping[str, object], scopes: Sequence[str]
    ) -> _VertexCredentialsObject:
        try:
            from google.auth import pluggable
        except ImportError:
            raise ImportError(GOOGLE_IMPORT_ERROR_MESSAGE)

        creds = pluggable.Credentials.from_info(json_obj)
        if scopes and hasattr(creds, "requires_scopes") and creds.requires_scopes:
            creds = creds.with_scopes(scopes)
        return creds

    def _credentials_from_identity_pool_with_aws(
        self, json_obj: Mapping[str, object], scopes: Sequence[str]
    ) -> _VertexCredentialsObject:
        try:
            from google.auth import aws
        except ImportError:
            raise ImportError(GOOGLE_IMPORT_ERROR_MESSAGE)

        creds = aws.Credentials.from_info(json_obj)
        if scopes and hasattr(creds, "requires_scopes") and creds.requires_scopes:
            creds = creds.with_scopes(scopes)
        return creds

    def _credentials_from_authorized_user(
        self, json_obj: Mapping[str, object], scopes: Sequence[str]
    ) -> _VertexCredentialsObject:
        try:
            import google.oauth2.credentials
        except ImportError:
            raise ImportError(GOOGLE_IMPORT_ERROR_MESSAGE)

        return google.oauth2.credentials.Credentials.from_authorized_user_info(json_obj, scopes=scopes)

    def _credentials_from_service_account(
        self, json_obj: Mapping[str, object], scopes: Sequence[str]
    ) -> _VertexCredentialsObject:
        try:
            import google.oauth2.service_account
        except ImportError:
            raise ImportError(GOOGLE_IMPORT_ERROR_MESSAGE)

        return google.oauth2.service_account.Credentials.from_service_account_info(json_obj, scopes=scopes)

    def _credentials_from_default_auth(self, scopes: Sequence[str]) -> tuple[_VertexCredentialsObject, str | None]:
        try:
            import google.auth as google_auth
        except ImportError:
            raise ImportError(GOOGLE_IMPORT_ERROR_MESSAGE)

        return google_auth.default(scopes=scopes)

    def default_credentials_project(self) -> str | None:
        try:
            from google.auth.exceptions import DefaultCredentialsError
        except ImportError:
            raise ImportError(GOOGLE_IMPORT_ERROR_MESSAGE)
        try:
            credentials, project = self._credentials_from_default_auth(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
        except DefaultCredentialsError:
            return None
        return project or credentials.quota_project_id

    def get_default_vertex_location(self) -> str:
        return "us-central1"

    def get_api_base(self, api_base: str | None, vertex_location: str | None) -> str:
        if api_base:
            return api_base
        return get_vertex_base_url(vertex_location or self.get_default_vertex_location())

    @staticmethod
    def create_vertex_url(
        vertex_location: str,
        vertex_project: str,
        partner: VertexPartnerProvider,
        stream: bool | None,
        model: str,
        api_base: str | None = None,
    ) -> str:
        """Return the base url for the vertex partner models"""

        if api_base is None:
            api_base = get_vertex_base_url(vertex_location)
        location_path: Final = f"projects/{vertex_project}/locations/{vertex_location}"
        raw_predict_method: Final = "streamRawPredict" if stream else "rawPredict"
        if partner == VertexPartnerProvider.llama:
            return join_api_base(api_base, f"v1/{location_path}/endpoints/openapi/chat/completions")
        elif partner == VertexPartnerProvider.mistralai:
            return join_api_base(
                api_base, f"v1/{location_path}/publishers/mistralai/models/{model}:{raw_predict_method}"
            )
        elif partner == VertexPartnerProvider.ai21:
            return join_api_base(
                api_base, f"v1beta1/{location_path}/publishers/ai21/models/{model}:{raw_predict_method}"
            )
        elif partner == VertexPartnerProvider.claude:
            return join_api_base(
                api_base, f"v1/{location_path}/publishers/anthropic/models/{model}:{raw_predict_method}"
            )

    def get_complete_vertex_url(
        self,
        custom_api_base: str | None,
        vertex_location: str | None,
        vertex_project: str | None,
        project_id: str,
        partner: VertexPartnerProvider,
        stream: bool | None,
        model: str,
    ) -> str:
        # Use get_vertex_region to handle global-only models
        resolved_location: Final = self.get_vertex_region(vertex_location, model)
        api_base = self.get_api_base(api_base=custom_api_base, vertex_location=resolved_location)
        default_api_base: Final = VertexBase.create_vertex_url(
            vertex_location=resolved_location,
            vertex_project=vertex_project or project_id,
            partner=partner,
            stream=stream,
            model=model,
            api_base=api_base,
        )

        if partner == VertexPartnerProvider.llama:
            return default_api_base

        if len(default_api_base.split(":")) > 1:
            endpoint = default_api_base.split(":")[-1]
        else:
            endpoint = ""

        _, api_base = self._check_custom_proxy(
            api_base=custom_api_base,
            custom_llm_provider="vertex_ai",
            gemini_api_key=None,
            endpoint=endpoint,
            stream=stream,
            auth_header=None,
            url=default_api_base,
            model=model,
            vertex_project=vertex_project or project_id,
            vertex_location=resolved_location,
            vertex_api_version="v1",  # Partner models typically use v1
        )
        return api_base

    def refresh_auth(self, credentials: _VertexCredentialsObject) -> None:
        try:
            from google.auth.transport.requests import (
                Request,
            )
        except ImportError:
            raise ImportError(GOOGLE_IMPORT_ERROR_MESSAGE)

        # ``credentials.refresh()`` is not safe to call concurrently on the
        # same credentials object, and this method is invoked from three
        # places that can run on different threads:
        #   - sync ``get_access_token``
        #   - the async slow path (via ``asyncify`` in a worker thread)
        #   - the background proactive refresh task (via ``asyncify``)
        with self._credential_refresh_lock(credentials):
            credentials.refresh(Request())

    def _credential_refresh_lock(self, credentials: _VertexCredentialsObject) -> threading.RLock:
        with self._credentials_cache_lock:
            try:
                return self._credential_refresh_locks.setdefault(credentials, threading.RLock())
            except TypeError:
                return self._unkeyable_credentials_refresh_lock

    def _refresh_if_still_needed(
        self,
        credentials: _VertexCredentialsObject,
        needs_refresh: Callable[[_VertexCredentialsObject], object],
    ) -> None:
        with self._credential_refresh_lock(credentials):
            if needs_refresh(credentials):
                verbose_logger.debug("Credentials expired, refreshing")
                self.refresh_auth(credentials)

    def _needs_blocking_refresh(self, credentials: _VertexCredentialsObject) -> bool:
        from google.auth.credentials import TokenState

        return not isinstance(credentials.token, str) or self._get_token_state(credentials) == TokenState.INVALID

    def _join_sync_token_flight(
        self, credential_cache_key: _VertexCredentialCacheKey
    ) -> tuple[Future[tuple[str, str]], bool]:
        with self._credentials_cache_lock:
            in_flight: Final = self._sync_token_flights.get(credential_cache_key)
            if in_flight is not None:
                return in_flight, False
            flight: Final[Future[tuple[str, str]]] = Future()
            self._sync_token_flights[credential_cache_key] = flight
            return flight, True

    @staticmethod
    def _refresh_rejected(error: Exception) -> bool:
        from google.auth.exceptions import RefreshError

        match error:
            case RefreshError(args=(str(), {"error": "invalid_grant"})):
                return True
            case _:
                return "Reauthentication is needed" in str(error)

    @staticmethod
    def _token_fetch_failed(error: Exception) -> bool:
        from google.auth.exceptions import RefreshError, TransportError

        return isinstance(error, (RefreshError, TransportError))

    def _acquire_async_refresh_lock(self, credential_cache_key: _VertexCredentialCacheKey) -> asyncio.Lock:
        """Increment the refcount and return the lock for ``credential_cache_key``.

        Every call must be paired with ``_release_async_refresh_lock`` once the
        caller is done with the lock so the entry can be pruned when no other
        coroutine is holding or waiting on it.
        """
        loop_state: Final = _SHARED_VERTEX_CREDENTIAL_CACHE.get_async_loop_state()
        lock: Final = loop_state.locks.setdefault(credential_cache_key, asyncio.Lock())
        loop_state.refcounts[credential_cache_key] = loop_state.refcounts.get(credential_cache_key, 0) + 1
        return lock

    def _release_async_refresh_lock(self, credential_cache_key: _VertexCredentialCacheKey, lock: asyncio.Lock) -> None:
        """Decrement the refcount and drop the lock entry when it reaches zero.

        Must be called only after the caller has released ``lock`` (i.e. once
        the surrounding ``async with`` has exited). asyncio is cooperative, so
        the decrement-then-pop sequence below runs atomically with respect to
        other coroutines.
        """
        loop_state: Final = _SHARED_VERTEX_CREDENTIAL_CACHE.get_async_loop_state()
        remaining: Final = loop_state.refcounts.get(credential_cache_key, 0) - 1
        if remaining > 0:
            loop_state.refcounts[credential_cache_key] = remaining
            return
        loop_state.refcounts.pop(credential_cache_key, None)
        if loop_state.locks.get(credential_cache_key) is lock:
            loop_state.locks.pop(credential_cache_key, None)

    def _try_get_cached_token(
        self,
        credential_cache_key: _VertexCredentialCacheKey,
        project_id: str | None,
    ) -> tuple[str, str] | None:
        """
        Look up cached credentials and return (token, project_id) if the token
        is FRESH. Returns None if not cached or not fresh.
        """
        from google.auth.credentials import TokenState

        creds, cached_project_id = self._unpack_cached_credentials(credential_cache_key)
        if (
            creds is not None
            and self._get_token_state(creds) == TokenState.FRESH
            and creds.token is not None
            and isinstance(creds.token, str)
        ):
            resolved_project: Final = project_id or cached_project_id
            if resolved_project:
                return creds.token, resolved_project
        return None

    def _try_get_usable_cached_token(
        self,
        credential_cache_key: _VertexCredentialCacheKey,
        project_id: str | None,
    ) -> tuple[str, str, "TokenState", _VertexCredentialsObject, str | None] | None:
        """
        Look up cached credentials and return usable token info for FRESH or
        STALE tokens (both are still valid for outbound requests). STALE
        tokens are returned along with their state and the underlying
        credentials object so the caller can schedule a background refresh
        without holding the per-key async lock.
        """
        from google.auth.credentials import TokenState

        creds, cached_project_id = self._unpack_cached_credentials(credential_cache_key)
        if creds is None:
            return None
        token_state: Final = self._get_token_state(creds)
        if token_state not in (TokenState.FRESH, TokenState.STALE):
            return None
        if creds.token is None or not isinstance(creds.token, str):
            return None
        resolved_project: Final = project_id or cached_project_id
        if not resolved_project:
            return None
        return creds.token, resolved_project, token_state, creds, cached_project_id

    def _unpack_cached_credentials(
        self, credential_cache_key: _VertexCredentialCacheKey
    ) -> tuple[_VertexCredentialsObject | None, str | None]:
        """
        Return (credentials, project_id) from the cache, or (None, None) if
        not cached. Handles both tuple and legacy cache formats.
        """
        with self._credentials_cache_lock:
            cached_entry: Final = self._credentials_project_mapping.get(credential_cache_key)
            if cached_entry is None:
                return None, None
            self._credentials_project_mapping.move_to_end(credential_cache_key)
        if isinstance(cached_entry, tuple):
            return cached_entry
        return cached_entry, cached_entry.quota_project_id or getattr(cached_entry, "project_id", None)

    def _load_auth_or_earlier_key_file(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        credential_cache_key: _VertexCredentialCacheKey,
    ) -> tuple[_VertexCredentialsObject | None, str | None]:
        try:
            return self.load_auth(credentials=credentials, project_id=project_id)
        except Exception as e:
            earlier: Final = (
                None
                if self._token_fetch_failed(e)
                else self._credentials_from_an_earlier_key_file(credential_cache_key, e)
            )
            if earlier is None:
                verbose_logger.exception(
                    "Failed to load vertex credentials. Check to see if credentials containing partial/invalid information. Error: %s",
                    e,
                )
                raise
            return earlier

    def _credentials_from_an_earlier_key_file(
        self, credential_cache_key: _VertexCredentialCacheKey, error: Exception
    ) -> tuple[_VertexCredentialsObject, str | None] | None:
        with self._credentials_cache_lock:
            earlier_key: Final = next(
                (
                    key
                    for key in reversed(self._credentials_project_mapping)
                    if _is_other_version_of_key_file(key, credential_cache_key)
                ),
                None,
            )
        if earlier_key is None:
            return None
        earlier_credentials, earlier_project_id = self._unpack_cached_credentials(earlier_key)
        if earlier_credentials is None:
            return None
        verbose_logger.warning(
            "Vertex: the replaced credentials file did not load, so the credentials loaded before it stay in use: %s",
            error,
        )
        return earlier_credentials, earlier_project_id

    def _cache_credentials(
        self,
        credential_cache_key: _VertexCredentialCacheKey,
        credentials: _VertexCredentialsObject,
        project_id: str | None,
        *,
        replace: bool = True,
    ) -> None:
        with self._credentials_cache_lock:
            if not replace and credential_cache_key in self._credentials_project_mapping:
                return
            self._credentials_project_mapping[credential_cache_key] = (credentials, project_id)
            self._credentials_project_mapping.move_to_end(credential_cache_key)
            while len(self._credentials_project_mapping) > max(0, DEFAULT_MAX_LRU_CACHE_SIZE):
                self._credentials_project_mapping.popitem(last=False)

    def _get_token_state(self, credentials: _VertexCredentialsObject) -> "TokenState":
        """
        Return the token state using google-auth's TokenState enum.

        Falls back to expired/valid checks if token_state is unavailable
        (e.g. older google-auth versions or mock objects in tests).
        """
        from google.auth.credentials import TokenState as _TokenState

        token_state: Final = getattr(credentials, "token_state", None)
        if isinstance(token_state, _TokenState):
            return token_state
        # Fallback for credentials without a real token_state (e.g. mocks)
        if getattr(credentials, "expired", True):
            return _TokenState.INVALID
        if getattr(credentials, "valid", False):
            return _TokenState.FRESH
        return _TokenState.INVALID

    async def _load_and_cache_credentials(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        credential_cache_key: _VertexCredentialCacheKey,
    ) -> tuple[_VertexCredentialsObject, str | None]:
        """Load credentials via load_auth (in thread) and cache the result."""
        _credentials, credential_project_id = await asyncify(self._load_auth_or_earlier_key_file)(
            credentials, project_id, credential_cache_key
        )
        if _credentials is None:
            raise ValueError("Could not resolve credentials")
        self._cache_credentials(credential_cache_key, _credentials, credential_project_id)
        return _credentials, credential_project_id

    async def _background_refresh_credentials(
        self,
        credentials: _VertexCredentialsObject,
    ) -> None:
        """
        Refresh credentials in the background without blocking the calling request.

        Called when the token is still valid but nearing expiry (proactive refresh).
        Errors are logged but not raised — the current token is still usable.
        """
        try:
            verbose_logger.debug("Background proactive credential refresh")
            await asyncify(self.refresh_auth)(credentials)
        except Exception:
            verbose_logger.debug(
                "Background credential refresh failed, will retry on next request",
                exc_info=True,
            )

    async def _await_in_flight_background_refresh(self, credential_cache_key: _VertexCredentialCacheKey) -> None:
        """Wait for an in-flight background refresh to finish, if any.

        google-auth's ``Credentials.refresh()`` is not safe to invoke
        concurrently on the same credentials object. Coroutines that need a
        blocking refresh must first drain any background refresh that was
        scheduled while a previous STALE token was being served.
        """
        existing_task: Final = self._background_refresh_tasks.get(credential_cache_key)
        if existing_task is None or existing_task.done():
            return
        try:
            await existing_task
        except Exception:
            # Background refresh failures are already logged inside
            # _background_refresh_credentials; the caller will fall through
            # to its own blocking refresh.
            pass

    def _schedule_background_refresh(
        self,
        credentials: _VertexCredentialsObject,
        credential_cache_key: _VertexCredentialCacheKey,
    ) -> None:
        """Kick off a single background refresh for ``credential_cache_key``.

        Skips scheduling if a refresh is already in flight. The done-callback
        guards against removing a newer task that has replaced this one in the
        tracking dict (done_callbacks are scheduled via ``call_soon``).
        """
        background_tasks: Final = self._background_refresh_tasks
        existing: Final = background_tasks.get(credential_cache_key)
        if existing is not None and not existing.done():
            return
        background_tasks.pop(credential_cache_key, None)
        task: Final = asyncio.create_task(self._background_refresh_credentials(credentials))

        def _drop_background_refresh_task(_fut: asyncio.Future[None]) -> None:
            if background_tasks.get(credential_cache_key) is _fut:
                background_tasks.pop(credential_cache_key, None)

        task.add_done_callback(_drop_background_refresh_task)
        background_tasks[credential_cache_key] = task

    def _ensure_access_token(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        custom_llm_provider: Literal[
            "vertex_ai", "vertex_ai_beta", "gemini"
        ],  # if it's vertex_ai or gemini (google ai studio)
    ) -> tuple[str, str]:
        """
        Returns auth token and project id
        """
        if custom_llm_provider == "gemini":
            return "", ""
        else:
            return self.get_access_token(
                credentials=credentials,
                project_id=project_id,
            )

    def ensure_access_token(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    ) -> tuple[str, str]:
        return self._ensure_access_token(credentials, project_id, custom_llm_provider)

    def _check_custom_proxy(
        self,
        api_base: str | None,
        custom_llm_provider: str,
        gemini_api_key: str | None,
        endpoint: str,
        stream: bool | None,
        auth_header: str | None,
        url: str,
        model: str | None = None,
        vertex_project: str | None = None,
        vertex_location: str | None = None,
        vertex_api_version: Literal["v1", "v1beta1"] | None = None,
        use_psc_endpoint_format: bool = False,
        collection_endpoint: bool = False,
    ) -> tuple[str | None, str]:
        """
        for cloudflare ai gateway - https://github.com/BerriAI/litellm/issues/4317

        Handles custom api_base for:
        1. Gemini (Google AI Studio) - constructs /models/{model}:{endpoint}, or {api_base}/{endpoint}
           for a collection endpoint
        2. Vertex AI with standard proxies - grafts the default vertex URL path onto the
           api_base when its path is empty or only an API version (/v1, /v1beta1);
           otherwise constructs {api_base}:{endpoint}, or, for a collection endpoint under an api_base
           naming a publisher model, the collection under that model's projects/{project}/locations/{location}
        3. Vertex AI with PSC endpoints - constructs full path structure
           {api_base}/v1/projects/{project}/locations/{location}/endpoints/{model}:{endpoint}
           (only when use_psc_endpoint_format=True)

        Args:
            use_psc_endpoint_format: If True, constructs PSC endpoint URL format.
                                     If False (default), uses api_base as-is and appends :{endpoint}
            collection_endpoint: True when `endpoint` names a collection resource such as
                                 cachedContents rather than a model action such as generateContent

        ## Returns
        - (auth_header, url) - Tuple[Optional[str], str]
        """
        if api_base:
            if custom_llm_provider == "gemini":
                if model is None and not collection_endpoint:
                    raise ValueError("Model parameter is required for Gemini custom API base URLs")
                url = join_api_base(api_base, endpoint if collection_endpoint else f"models/{model}:{endpoint}")
                if gemini_api_key is None:
                    raise ValueError(
                        "Missing Gemini API key. Set the GEMINI_API_KEY or GOOGLE_API_KEY environment variable."
                    )
                auth_header = {"x-goog-api-key": gemini_api_key}
            else:
                # For Vertex AI
                if use_psc_endpoint_format:
                    # User explicitly specified PSC endpoint format
                    # Construct full PSC/custom endpoint URL
                    if not (vertex_project and vertex_location and model):
                        raise ValueError(
                            "vertex_project, vertex_location, and model are required when use_psc_endpoint_format=True"
                        )
                    # Strip routing prefixes (bge/, gemma/, etc.) for endpoint URL construction
                    model_for_url: Final = get_vertex_base_model_name(model=model)
                    # Format: {api_base}/v1/projects/{project}/locations/{location}/endpoints/{model}:{endpoint}
                    version: Final = vertex_api_version or "v1"
                    url = join_api_base(
                        api_base,
                        f"{version}/projects/{vertex_project}/locations/{vertex_location}"
                        f"/endpoints/{model_for_url}:{endpoint}",
                    )
                elif urlparse(api_base).path in ("", "/"):
                    url = join_api_base(api_base, urlparse(url).path)
                elif urlparse(api_base).path.rstrip("/") in ("/v1", "/v1beta1") and "/projects/" in urlparse(url).path:
                    url = graft_default_vertex_path(api_base=api_base, default_url=url)
                else:
                    model_location: Final = publisher_model_location(api_base) if collection_endpoint else None
                    url = (
                        f"{api_base.rstrip('/')}:{endpoint}"
                        if model_location is None
                        else join_api_base(model_location.parent_url, endpoint)
                    )
            if stream is True:
                parsed_stream_url: Final = urlparse(url)
                stream_query: Final = f"{parsed_stream_url.query}&alt=sse" if parsed_stream_url.query else "alt=sse"
                url = parsed_stream_url._replace(query=stream_query).geturl()
        return auth_header, url

    def _get_token_and_url(
        self,
        model: str,
        auth_header: str | None,
        gemini_api_key: str | None,
        vertex_project: str | None,
        vertex_location: str | None,
        vertex_credentials: VERTEX_CREDENTIALS_TYPES | None,
        stream: bool | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
        api_base: str | None,
        should_use_v1beta1_features: bool | None = False,
        mode: all_gemini_url_modes = "chat",
        use_psc_endpoint_format: bool = False,
    ) -> tuple[str | None, str]:
        """
        Internal function. Returns the token and url for the call.

        Handles logic if it's google ai studio vs. vertex ai.

        Returns
            token, url
        """
        version: Literal["v1beta1", "v1"] | None = None
        if custom_llm_provider == "gemini":
            if not gemini_api_key:
                raise ValueError(
                    "Missing Gemini API key. Set the GEMINI_API_KEY or GOOGLE_API_KEY environment variable."
                )
            url, endpoint = get_gemini_url(
                mode=mode,
                model=model,
                stream=stream,
            )
            auth_header = {"x-goog-api-key": gemini_api_key}
        else:
            vertex_location = self.get_vertex_region(
                vertex_region=vertex_location,
                model=model,
            )

            ### SET RUNTIME ENDPOINT ###
            version = "v1beta1" if should_use_v1beta1_features is True else "v1"
            url, endpoint = get_vertex_url(
                mode=mode,
                model=model,
                stream=stream,
                vertex_project=vertex_project,
                vertex_location=vertex_location,
                vertex_api_version=version,
            )

        return self._check_custom_proxy(
            api_base=api_base,
            auth_header=auth_header,
            custom_llm_provider=custom_llm_provider,
            gemini_api_key=gemini_api_key,
            endpoint=endpoint,
            stream=stream,
            url=url,
            model=model,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_api_version=version,
            use_psc_endpoint_format=use_psc_endpoint_format,
        )

    def get_token_and_url(
        self,
        model: str,
        auth_header: str | None,
        gemini_api_key: str | None,
        vertex_project: str | None,
        vertex_location: str | None,
        vertex_credentials: VERTEX_CREDENTIALS_TYPES | None,
        stream: bool | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
        api_base: str | None,
        should_use_v1beta1_features: bool | None = False,
        mode: all_gemini_url_modes = "chat",
        use_psc_endpoint_format: bool = False,
    ) -> tuple[str | None, str]:
        return self._get_token_and_url(
            model,
            auth_header,
            gemini_api_key,
            vertex_project,
            vertex_location,
            vertex_credentials,
            stream,
            custom_llm_provider,
            api_base,
            should_use_v1beta1_features,
            mode,
            use_psc_endpoint_format,
        )

    def _handle_reauthentication(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        credential_cache_key: _VertexCredentialCacheKey,
        error: Exception,
    ) -> tuple[str, str]:
        """
        Handle reauthentication when credentials refresh fails.

        This method clears the cached credentials and attempts to reload them once.
        It should only be called when Google rejects the cached credentials' refresh,
        e.g. "Reauthentication is needed" or a key file rotated to a new key.

        Args:
            credentials: The original credentials
            project_id: The project ID
            credential_cache_key: The cache key to clear
            error: The original error that triggered reauthentication

        Returns:
            Tuple of (access_token, project_id)

        Raises:
            The original error if reauthentication fails
        """
        verbose_logger.debug(
            "Handling reauthentication for project_id: %s. Clearing cache and retrying once.", project_id
        )

        # Clear the cached credentials
        with self._credentials_cache_lock:
            self._credentials_project_mapping.pop(credential_cache_key, None)
            self._credentials_project_mapping.pop((credential_cache_key[0], project_id), None)

        # Retry once with _retry_reauth=True to prevent infinite recursion
        try:
            return self.get_access_token(
                credentials=credentials,
                project_id=credential_cache_key[1],
                _retry_reauth=True,
            )
        except Exception as retry_error:
            verbose_logger.error(
                "Reauthentication retry failed for project_id: %s. Original error: %s. Retry error: %s",
                project_id,
                error,
                retry_error,
            )
            # Re-raise the original error for better context
            raise error

    async def _handle_reauthentication_async(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        credential_cache_key: _VertexCredentialCacheKey,
        error: Exception,
    ) -> tuple[str, str]:
        """
        Async reauthentication retry that stays within the per-key async lock.
        """
        verbose_logger.debug(
            "Handling async reauthentication for project_id: %s. Clearing cache and retrying once.", project_id
        )

        with self._credentials_cache_lock:
            self._credentials_project_mapping.pop(credential_cache_key, None)
            self._credentials_project_mapping.pop((credential_cache_key[0], project_id), None)

        try:
            (
                _credentials,
                credential_project_id,
            ) = await self._load_and_cache_credentials(
                credentials=credentials,
                project_id=project_id,
                credential_cache_key=credential_cache_key,
            )
            if project_id is None and isinstance(credential_project_id, str):
                project_id = credential_project_id
                resolved_cache_key: Final = (credential_cache_key[0], project_id)
                # Always overwrite — any pre-existing entry at the resolved key
                # references the OLD credentials object we just replaced, and
                # leaving it would force the next request to do a redundant
                # refresh/reauth before realizing the cached creds are stale.
                self._cache_credentials(resolved_cache_key, _credentials, credential_project_id)

            await asyncify(self._refresh_if_still_needed)(_credentials, self._needs_blocking_refresh)
            if _credentials.token is None or not isinstance(_credentials.token, str):
                raise ValueError(
                    f"Could not resolve credentials token. Got None or non-string token (type={type(_credentials.token).__name__})"
                )
            if project_id is None:
                raise GoogleProjectNotResolvedError()

            return _credentials.token, project_id
        except Exception as retry_error:
            verbose_logger.error(
                "Async reauthentication retry failed for project_id: %s. Original error: %s. Retry error: %s",
                project_id,
                error,
                retry_error,
            )
            raise error

    def get_access_token(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        _retry_reauth: bool = False,
    ) -> tuple[str, str]:
        """
        Get access token and project id

        1. Check if credentials are already in self._credentials_project_mapping
        2. If not, load credentials and add to self._credentials_project_mapping
        3. Check if loaded credentials have expired
        4. If expired, refresh credentials
        5. Return access token and project id

        Args:
            credentials: The credentials to use for authentication
            project_id: The Google Cloud project ID
            _retry_reauth: Internal flag to prevent infinite recursion during reauthentication

        Returns:
            Tuple of (access_token, project_id)
        """

        cache_credentials: Final = _credential_cache_identity(credentials)
        credential_cache_key: Final = (cache_credentials, project_id)
        verbose_logger.debug("Checking cached credentials for project_id: %s", project_id)
        if _retry_reauth:
            return self._resolve_access_token(credentials, project_id, credential_cache_key, _retry_reauth=True)
        flight, leads = self._join_sync_token_flight(credential_cache_key)
        if not leads:
            return flight.result()
        try:
            flight.set_result(self._resolve_access_token(credentials, project_id, credential_cache_key))
        except BaseException as e:
            flight.set_exception(e)
            raise
        finally:
            with self._credentials_cache_lock:
                self._sync_token_flights.pop(credential_cache_key, None)
        return flight.result()

    def _resolve_access_token(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        credential_cache_key: _VertexCredentialCacheKey,
        _retry_reauth: bool = False,
    ) -> tuple[str, str]:
        cache_credentials: Final = credential_cache_key[0]
        _credentials, credential_project_id = self._unpack_cached_credentials(credential_cache_key)
        if _credentials is not None:
            verbose_logger.debug("Cached credentials found for project_id: %s.", project_id)
            verbose_logger.debug(
                "Using cached credentials for project_id: %s",
                credential_project_id,
            )

        else:
            verbose_logger.debug(
                "Credential cache key not found for project_id: %s, loading new credentials", project_id
            )

            _credentials, credential_project_id = self._load_auth_or_earlier_key_file(
                credentials, project_id, credential_cache_key
            )

            if _credentials is None:
                raise ValueError(
                    f"Could not resolve credentials - either dynamically or from environment, for project_id: {project_id}"
                )
            # Cache the project_id and credentials from load_auth result (resolved project_id)
            self._cache_credentials(credential_cache_key, _credentials, credential_project_id)

        ## VALIDATE CREDENTIALS
        verbose_logger.debug("Validating credentials")
        if project_id is None and credential_project_id is not None and isinstance(credential_project_id, str):
            project_id = credential_project_id
            # Update cache with resolved project_id for future lookups
            resolved_cache_key: Final = (cache_credentials, project_id)
            self._cache_credentials(resolved_cache_key, _credentials, credential_project_id, replace=False)

        # Check if credentials are None before accessing attributes
        if _credentials is None:
            raise ValueError("Credentials are None after loading")

        if _credentials.expired:
            try:
                self._refresh_if_still_needed(_credentials, lambda loaded: loaded.expired)
            except Exception as e:
                # if refresh fails, it's possible the user has re-authenticated via `gcloud auth application-default login`
                # or rotated the key file, so we should try to reload the credentials by clearing the cache and retrying
                if self._refresh_rejected(e) and not _retry_reauth:
                    return self._handle_reauthentication(
                        credentials=credentials,
                        project_id=project_id,
                        credential_cache_key=credential_cache_key,
                        error=e,
                    )
                raise e

        ## VALIDATION STEP
        if _credentials.token is None or not isinstance(_credentials.token, str):
            raise ValueError(
                f"Could not resolve credentials token. Got None or non-string token (type={type(_credentials.token).__name__})"
            )

        if project_id is None:
            raise GoogleProjectNotResolvedError()

        return _credentials.token, project_id

    async def get_access_token_async(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
    ) -> tuple[str, str]:
        """
        Async version of get_access_token with single-flight refresh coordination.

        Prevents thundering herd: when credentials expire under high concurrency,
        only one coroutine refreshes while others wait on the lock. Uses native
        async refresh for service_account and authorized_user credentials.
        """
        from google.auth.credentials import TokenState

        cache_credentials: Final = _credential_cache_identity(credentials)
        credential_cache_key: Final = (cache_credentials, project_id)

        # === FAST PATH (no lock) ===
        # If credentials are FRESH or STALE, return immediately without
        # touching the per-key async lock. STALE tokens are still usable;
        # we kick off a deduplicated background refresh so subsequent
        # requests get a fresh token, but we must not serialize concurrent
        # callers on the lock just to schedule that refresh.
        usable: Final = self._try_get_usable_cached_token(credential_cache_key, project_id)
        if usable is not None:
            cached_token, resolved_project, token_state, creds, _cached_project_id = usable
            if token_state == TokenState.STALE:
                self._schedule_background_refresh(creds, credential_cache_key)
            return cached_token, resolved_project

        # === SLOW PATH (per-key lock) ===
        lock: Final = self._acquire_async_refresh_lock(credential_cache_key)
        try:
            async with lock:
                # Double-check after acquiring lock — another coroutine may have refreshed.
                cached = self._try_get_cached_token(credential_cache_key, project_id)
                if cached is not None:
                    return cached

                _credentials, credential_project_id = self._unpack_cached_credentials(credential_cache_key)

                # Load credentials if not cached
                if _credentials is None:
                    (
                        _credentials,
                        credential_project_id,
                    ) = await self._load_and_cache_credentials(credentials, project_id, credential_cache_key)

                # Resolve project_id from credentials if not provided
                if project_id is None and isinstance(credential_project_id, str):
                    project_id = credential_project_id
                    resolved_cache_key: Final = (cache_credentials, project_id)
                    # Always overwrite — a pre-existing entry at the resolved
                    # key may reference stale credentials (e.g. from before a
                    # reauth that only repopulated the unresolved key), which
                    # would force the next request through an unnecessary
                    # refresh/reauth cycle.
                    self._cache_credentials(resolved_cache_key, _credentials, credential_project_id)

                # Use google-auth's token_state to decide refresh strategy:
                # - STALE: token is usable but within REFRESH_THRESHOLD (3:45) of
                #   expiry — return it immediately and refresh in the background.
                # - INVALID: token is expired or missing — must block on refresh.
                token_state = self._get_token_state(_credentials)

                if token_state == TokenState.STALE:
                    if project_id is None:
                        raise GoogleProjectNotResolvedError()
                    current_token: Final = _credentials.token
                    if current_token is None or not isinstance(current_token, str):
                        # Token is malformed despite STALE state — block on a full
                        # refresh using the same path as INVALID credentials.
                        token_state = TokenState.INVALID
                    else:
                        self._schedule_background_refresh(
                            _credentials,
                            credential_cache_key,
                        )
                        return current_token, project_id

                if token_state == TokenState.INVALID:
                    # Drain any in-flight background refresh before invoking
                    # refresh_auth ourselves; google-auth's
                    # Credentials.refresh() is not safe to call concurrently
                    # on the same credentials object, and the background task
                    # runs outside this lock.
                    await self._await_in_flight_background_refresh(credential_cache_key)
                    cached = self._try_get_cached_token(credential_cache_key, project_id)
                    if cached is not None:
                        return cached

                    # Token is expired or missing — must block until refresh completes.
                    try:
                        verbose_logger.debug("Credentials expired, refreshing")
                        await asyncify(self._refresh_if_still_needed)(_credentials, self._needs_blocking_refresh)
                    except Exception as e:
                        if self._refresh_rejected(e):
                            verbose_logger.debug("Reauthentication needed, clearing cache and retrying")
                            return await self._handle_reauthentication_async(
                                credentials=credentials,
                                project_id=project_id,
                                credential_cache_key=credential_cache_key,
                                error=e,
                            )
                        raise

                # Final validation
                if _credentials.token is None or not isinstance(_credentials.token, str):
                    raise ValueError(
                        f"Could not resolve credentials token. Got None or non-string token (type={type(_credentials.token).__name__})"
                    )
                if project_id is None:
                    raise GoogleProjectNotResolvedError()

                return _credentials.token, project_id
        finally:
            self._release_async_refresh_lock(credential_cache_key, lock)

    async def _ensure_access_token_async(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        custom_llm_provider: Literal[
            "vertex_ai", "vertex_ai_beta", "gemini"
        ],  # if it's vertex_ai or gemini (google ai studio)
    ) -> tuple[str, str]:
        """
        Async version of _ensure_access_token
        """
        if custom_llm_provider == "gemini":
            return "", ""
        else:
            return await self.get_access_token_async(
                credentials=credentials,
                project_id=project_id,
            )

    async def ensure_access_token_async(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    ) -> tuple[str, str]:
        return await self._ensure_access_token_async(credentials, project_id, custom_llm_provider)

    def set_headers(
        self, auth_header: str | None, extra_headers: Mapping[str, _HeaderValue] | None
    ) -> dict[str, _HeaderValue | str]:
        headers: Final[dict[str, _HeaderValue | str]] = {
            "Content-Type": "application/json",
        }
        if auth_header is not None:
            headers["Authorization"] = f"Bearer {auth_header}"
        if extra_headers is not None:
            headers.update(extra_headers)

        return headers

    @staticmethod
    def get_vertex_ai_project(litellm_params: dict) -> str | None:
        return (
            litellm_params.pop("vertex_project", None)
            or litellm_params.pop("vertex_ai_project", None)
            or litellm.vertex_project
            or get_secret_str("VERTEXAI_PROJECT")
        )

    @staticmethod
    def get_vertex_ai_credentials(litellm_params: dict) -> str | None:
        return (
            litellm_params.pop("vertex_credentials", None)
            or litellm_params.pop("vertex_ai_credentials", None)
            or get_secret_str("VERTEXAI_CREDENTIALS")
        )

    @staticmethod
    def get_vertex_ai_location(litellm_params: dict) -> str | None:
        return (
            litellm_params.pop("vertex_location", None)
            or litellm_params.pop("vertex_ai_location", None)
            or litellm.vertex_location
            or get_secret_str("VERTEXAI_LOCATION")
            or get_secret_str("VERTEX_LOCATION")
        )

    @staticmethod
    def safe_get_vertex_ai_project(litellm_params: dict) -> str | None:
        """
        Safely get Vertex AI project without mutating the litellm_params dict.

        Unlike get_vertex_ai_project(), this does NOT pop values from the dict,
        making it safe to call multiple times with the same litellm_params.

        Args:
            litellm_params: Dictionary containing Vertex AI parameters

        Returns:
            Vertex AI project ID or None
        """
        return (
            litellm_params.get("vertex_project")
            or litellm_params.get("vertex_ai_project")
            or litellm.vertex_project
            or get_secret_str("VERTEXAI_PROJECT")
        )

    @staticmethod
    def safe_get_vertex_ai_credentials(litellm_params: dict) -> str | None:
        """
        Safely get Vertex AI credentials without mutating the litellm_params dict.

        Unlike get_vertex_ai_credentials(), this does NOT pop values from the dict,
        making it safe to call multiple times with the same litellm_params.

        Args:
            litellm_params: Dictionary containing Vertex AI parameters

        Returns:
            Vertex AI credentials or None
        """
        return (
            litellm_params.get("vertex_credentials")
            or litellm_params.get("vertex_ai_credentials")
            or get_secret_str("VERTEXAI_CREDENTIALS")
        )

    @staticmethod
    def explicit_vertex_ai_location(params: Mapping[str, object]) -> str | None:
        """
        The location explicitly configured in the given params, without any
        module-level or environment fallback. None when not configured.
        """
        for configured in (params.get("vertex_location"), params.get("vertex_ai_location")):
            if isinstance(configured, str) and configured:
                return configured
        return None

    @staticmethod
    def safe_get_vertex_ai_location(litellm_params: Mapping[str, object]) -> str | None:
        """
        Safely get Vertex AI location without mutating the litellm_params dict.

        Unlike get_vertex_ai_location(), this does NOT pop values from the dict,
        making it safe to call multiple times with the same litellm_params.

        Args:
            litellm_params: Dictionary containing Vertex AI parameters

        Returns:
            Vertex AI location/region or None
        """
        return (
            VertexBase.explicit_vertex_ai_location(litellm_params)
            or litellm.vertex_location
            or get_secret_str("VERTEXAI_LOCATION")
            or get_secret_str("VERTEX_LOCATION")
        )
