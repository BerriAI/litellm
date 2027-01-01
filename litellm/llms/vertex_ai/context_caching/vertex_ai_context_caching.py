import asyncio
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import Future
from concurrent.futures import TimeoutError as DownloadTimeoutError
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from threading import Thread
from typing import Final, Literal

import httpx
from pydantic import ConfigDict, RootModel, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.caching.caching import Cache, LiteLLMCacheType
from litellm.constants import NON_LLM_CONNECTION_TIMEOUT
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    RemoteMedia,
    async_inline_remote_media,
    content_bytes,
    has_remote_media,
    inline_remote_media,
    with_link_media_types,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import split_leading_system_run
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
)
from litellm.llms.openai.openai import AllMessageValues
from litellm.types.llms.openai import ChatCompletionToolParam
from litellm.utils import get_prompt_cache_min_tokens, is_prompt_caching_valid_prompt

from ..common_utils import (
    GEMINI_FILES_API_URI_PREFIXES,
    VertexAIError,
    gemini_creates_explicit_context_caches,
    gemini_fetches_url_itself,
    get_supports_system_message,
    get_vertex_base_url,
)
from ..gemini.transformation import (
    openai_messages_may_need_sync_media_fetch,
    reject_system_message_videos,
    should_inline_remote_media,
    vertex_link_mime_type,
)
from ..vertex_llm_base import VertexBase, publisher_model_location
from .known_cached_contents import KnownCachedContents, known_cached_contents
from .transformation import (
    cached_block_ttl,
    cached_messages_end_on_supported_turn,
    extract_ttl_from_cached_messages,
    reject_unusable_tool_call_arguments,
    separate_cached_messages,
    transform_openai_messages_to_gemini_context_caching,
)

local_cache_obj: Final = Cache(type=LiteLLMCacheType.LOCAL)  # only used for calling 'get_cache_key' function

MAX_PAGINATION_PAGES: Final = 100  # Reasonable upper bound for pagination


def _cache_key(
    cached_messages: Sequence[AllMessageValues], ttl: str | None, tools: object, tool_choice: object, model: str
) -> str:
    key: Final = local_cache_obj.get_cache_key(
        messages=cached_messages, tools=tools, tool_choice=tool_choice, model=model
    )
    return key if ttl == extract_ttl_from_cached_messages(cached_messages) else f"{key}-{ttl}"


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _CachedContentItem(TypedDict):
    displayName: ReadOnly[NotRequired[object]]
    name: ReadOnly[NotRequired[str | None]]
    expireTime: ReadOnly[NotRequired[str | None]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _CachedContentListBody(TypedDict):
    cachedContents: ReadOnly[NotRequired[Sequence[_CachedContentItem]]]
    nextPageToken: ReadOnly[NotRequired[str | None]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _CachedContentUsageMetadata(TypedDict):
    totalTokenCount: ReadOnly[NotRequired[int | None]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _CreatedCachedContent(TypedDict):
    name: ReadOnly[NotRequired[str | None]]
    expireTime: ReadOnly[NotRequired[str | None]]
    usageMetadata: ReadOnly[NotRequired[_CachedContentUsageMetadata | None]]


class _CachedContentListBodyRoot(RootModel[_CachedContentListBody]):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)


class _CreatedCachedContentRoot(RootModel[_CreatedCachedContent]):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)


_TOOL_PARAMS: Final = ("tools", "tool_choice")


def _sync_cache_client(timeout: float | httpx.Timeout | None) -> HTTPHandler:
    if timeout is None:
        return HTTPHandler()
    return HTTPHandler(timeout=httpx.Timeout(timeout) if isinstance(timeout, (float, int)) else timeout)


class _CachedContentsNotServedError(VertexAIError):
    pass


class _CacheCannotDownloadWebMediaError(Exception):
    pass


def _auth_headers(token: str | Mapping[str, str] | None) -> Mapping[str, str]:
    if token is None:
        return {}
    return {"Authorization": f"Bearer {token}"} if isinstance(token, str) else token


def _cache_request_headers(
    token: str | Mapping[str, str] | None, extra_headers: Mapping[str, str] | None
) -> dict[str, str]:  # mutable-ok: passed through to the HTTP client, which takes a dict
    return {"Content-Type": "application/json", **_auth_headers(token), **(extra_headers or {})}


def _record_cache_creation_tokens(logging_obj: Logging, created: _CreatedCachedContent) -> None:
    tokens: Final = (created.get("usageMetadata") or {}).get("totalTokenCount") or 0
    logging_obj.vertex_ai_cache_creation_input_tokens = max(tokens, 0)  # rebind-ok: set provider count


def _wait_seconds(timeout: float | httpx.Timeout | None) -> float | None:
    match timeout:
        case httpx.Timeout():
            return timeout.read
        case _:
            return timeout


@dataclass(frozen=True, slots=True)
class _CacheTarget:
    model: str
    project: str | None
    location: str | None


def _cache_target(
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    api_base: str | None,
    model: str,
    vertex_project: str | None,
    vertex_location: str | None,
) -> _CacheTarget:
    model_location: Final = (
        None if custom_llm_provider == "gemini" or api_base is None else publisher_model_location(api_base)
    )
    if model_location is None:
        return _CacheTarget(model=model, project=vertex_project, location=vertex_location)
    return _CacheTarget(model=model_location.model, project=model_location.project, location=model_location.location)


def _prompt_cache_min_tokens(models: Sequence[str], custom_llm_provider: str) -> int:
    return max(
        get_prompt_cache_min_tokens(
            model if model.startswith(custom_llm_provider) else f"{custom_llm_provider}/{model}"
        )
        for model in models
    )


def _conversation_turns_start(
    cached_messages: Sequence[AllMessageValues],
    model: str,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
) -> int:
    if not get_supports_system_message(model=model, custom_llm_provider=custom_llm_provider):
        return 0
    leading_system_run, _ = split_leading_system_run(cached_messages)
    return len(leading_system_run)


def _inlines_all_but_youtube_and_files_api_links(media: RemoteMedia) -> bool:
    return not gemini_fetches_url_itself(media.url)


def _cache_inlines(
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"], downloads_web_media_gemini_fetches: bool
) -> Callable[[RemoteMedia], bool]:
    if downloads_web_media_gemini_fetches:
        return _inlines_all_but_youtube_and_files_api_links
    return should_inline_remote_media(custom_llm_provider)


def _links_web_media_gemini_fetches(
    cached_messages: Sequence[AllMessageValues],
    model: str,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    cache_inlines: Callable[[RemoteMedia], bool],
) -> bool:
    turns_start: Final = _conversation_turns_start(cached_messages, model, custom_llm_provider)
    return has_remote_media(
        cached_messages[turns_start:],
        lambda media: not cache_inlines(media) and not media.url.startswith(GEMINI_FILES_API_URI_PREFIXES),
    )


# https://docs.cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-create
_VERTEX_CACHED_CONTENT_MAX_BYTES: Final = 10 * 1024 * 1024
# Vertex counts more of a cache than content_bytes measures, so downloads stop short of its limit
_CACHE_DOWNLOAD_BUDGET_BYTES: Final = 10_000_000
_VERTEX_DEFAULT_CACHE_TTL_SECONDS: Final = 3600.0


def _cache_bytes_left(
    limit: int, system_messages: Sequence[AllMessageValues], turns: Sequence[AllMessageValues], tools: object
) -> int:
    return limit - content_bytes((*system_messages, *turns)) - content_bytes(tools)


def _download_seconds(timeout: float | httpx.Timeout | None) -> float:
    request_seconds: Final = _wait_seconds(timeout)
    return NON_LLM_CONNECTION_TIMEOUT if request_seconds is None else min(request_seconds, NON_LLM_CONNECTION_TIMEOUT)


def _download_timed_out(seconds: float) -> str:
    return f"The web media download did not finish within {seconds:g} s."


def _cache_link_type(cache_inlines: Callable[[RemoteMedia], bool], media: RemoteMedia) -> str | None:
    return vertex_link_mime_type(media) if cache_inlines(media) else None


def _cache_downloads(
    cache_inlines: Callable[[RemoteMedia], bool], request_inlines: Callable[[RemoteMedia], bool], media: RemoteMedia
) -> bool:
    return cache_inlines(media) and not request_inlines(media)


def _cache_downloads_of(
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"], cache_inlines: Callable[[RemoteMedia], bool]
) -> Callable[[RemoteMedia], bool]:
    return partial(_cache_downloads, cache_inlines, should_inline_remote_media(custom_llm_provider))


def _carries_cache_downloads(
    cached_messages: Sequence[AllMessageValues],
    model: str,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    cache_inlines: Callable[[RemoteMedia], bool],
) -> bool:
    turns_start: Final = _conversation_turns_start(cached_messages, model, custom_llm_provider)
    return has_remote_media(cached_messages[turns_start:], _cache_downloads_of(custom_llm_provider, cache_inlines))


def _through_last_cache_download(
    cached_messages: Sequence[AllMessageValues],
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    cache_inlines: Callable[[RemoteMedia], bool],
) -> Sequence[AllMessageValues]:
    downloads: Final = _cache_downloads_of(custom_llm_provider, cache_inlines)
    last_download: Final = max(
        (index for index, message in enumerate(cached_messages) if has_remote_media((message,), downloads)),
        default=len(cached_messages) - 1,
    )
    return cached_messages[: last_download + 1]


def _cache_and_fallback_keys(
    cached_messages: Sequence[AllMessageValues],
    ttl: str | None,
    tools: object,
    tool_choice: object,
    model: str,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    cache_inlines: Callable[[RemoteMedia], bool],
) -> tuple[str, str]:
    cache_key: Final = _cache_key(cached_messages, ttl, tools, tool_choice, model)
    through_last_download: Final = _through_last_cache_download(cached_messages, custom_llm_provider, cache_inlines)
    if len(through_last_download) == len(cached_messages):
        return cache_key, cache_key
    return cache_key, _cache_key(through_last_download, ttl, tools, tool_choice, model)


def _warn_cache_fallback(error: _CacheCannotDownloadWebMediaError) -> None:
    verbose_logger.warning(
        "Vertex AI context caching could not download or cache the web media before the cache mark, so it caches only "
        "the system prompt and sends the media link uncached. Debug logs give the reason."
    )
    verbose_logger.debug("Vertex AI context caching: %s", error)


def _cache_create_error(
    error: httpx.HTTPStatusError | httpx.TimeoutException, carries_downloads: Callable[[], bool]
) -> Exception:
    if isinstance(error, httpx.TimeoutException):
        return VertexAIError(status_code=408, message="Timeout error occurred.")
    if error.response.status_code == 400 and carries_downloads():
        return _CacheCannotDownloadWebMediaError(
            f"Vertex AI refused the cache with the downloaded web media: {error.response.text}"
        )
    return VertexAIError(status_code=error.response.status_code, message=error.response.text)


@contextmanager
def _cache_create_failures(carries_downloads: Callable[[], bool]) -> Generator[None]:
    try:
        yield
    except (httpx.HTTPStatusError, httpx.TimeoutException) as error:
        raise _cache_create_error(error, carries_downloads) from error
    except litellm.Timeout as error:
        if not carries_downloads():
            raise
        raise _CacheCannotDownloadWebMediaError(
            f"Vertex AI did not finish the cache with the downloaded web media in time: {error}"
        ) from error


def _fallback_seconds(ttl: str | None) -> float:
    return (
        _VERTEX_DEFAULT_CACHE_TTL_SECONDS
        if ttl is None
        else min(float(ttl.removesuffix("s")), _VERTEX_DEFAULT_CACHE_TTL_SECONDS)
    )


def _inline_cached_turns(
    cached_messages: Sequence[AllMessageValues],
    model: str,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    cache_inlines: Callable[[RemoteMedia], bool],
    tools: object,
    timeout: float | httpx.Timeout | None,
) -> tuple[AllMessageValues, ...]:
    turns_start: Final = _conversation_turns_start(cached_messages, model, custom_llm_provider)
    inlined: Final = inline_remote_media(
        list(cached_messages[turns_start:]), should_inline=should_inline_remote_media(custom_llm_provider)
    )
    if not has_remote_media(inlined, cache_inlines):
        return (*cached_messages[:turns_start], *inlined)
    turns: Final = with_link_media_types(inlined, partial(_cache_link_type, cache_inlines))
    seconds: Final = _download_seconds(timeout)
    downloads: Final[Future[Sequence[AllMessageValues]]] = Future()
    Thread(
        target=_settle,
        args=(
            downloads,
            partial(
                inline_remote_media,
                turns,
                should_inline=cache_inlines,
                max_total_bytes=_cache_bytes_left(
                    _CACHE_DOWNLOAD_BUDGET_BYTES, cached_messages[:turns_start], turns, tools
                ),
                timeout=seconds,
            ),
        ),
        name="litellm-vertex-cache-download",
        daemon=True,
    ).start()
    try:
        cache_turns: Final = downloads.result(timeout=seconds)
    except litellm.ImageFetchError as error:
        raise _CacheCannotDownloadWebMediaError(error) from error
    except DownloadTimeoutError as error:
        raise _CacheCannotDownloadWebMediaError(_download_timed_out(seconds)) from error
    return (*cached_messages[:turns_start], *cache_turns)


def _settle(downloads: Future[Sequence[AllMessageValues]], download: Callable[[], Sequence[AllMessageValues]]) -> None:
    try:
        downloads.set_result(download())
    except Exception as error:  # noqa: BLE001  # the waiting caller re-raises whatever the download raised
        downloads.set_exception(error)


async def _async_inline_cached_turns(
    cached_messages: Sequence[AllMessageValues],
    model: str,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    cache_inlines: Callable[[RemoteMedia], bool],
    tools: object,
    timeout: float | httpx.Timeout | None,
) -> tuple[AllMessageValues, ...]:
    turns_start: Final = _conversation_turns_start(cached_messages, model, custom_llm_provider)
    inlined: Final = await async_inline_remote_media(
        list(cached_messages[turns_start:]), should_inline=should_inline_remote_media(custom_llm_provider)
    )
    turns: Final = with_link_media_types(inlined, partial(_cache_link_type, cache_inlines))
    seconds: Final = _download_seconds(timeout)
    try:
        cache_turns: Final = await asyncio.wait_for(
            async_inline_remote_media(
                turns,
                should_inline=cache_inlines,
                max_total_bytes=_cache_bytes_left(
                    _CACHE_DOWNLOAD_BUDGET_BYTES, cached_messages[:turns_start], turns, tools
                ),
                timeout=seconds,
            ),
            seconds,
        )
    except litellm.ImageFetchError as error:
        raise _CacheCannotDownloadWebMediaError(error) from error
    except asyncio.TimeoutError as error:
        raise _CacheCannotDownloadWebMediaError(_download_timed_out(seconds)) from error
    return (*cached_messages[:turns_start], *cache_turns)


def _clears_the_cache_floor(
    cached_messages: Sequence[AllMessageValues],
    tools: Sequence[ChatCompletionToolParam] | None,
    deployment_model: str,
    cache_model: str,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
) -> bool:
    return is_prompt_caching_valid_prompt(
        model=cache_model,
        messages=list(cached_messages),
        tools=None if tools is None else list(tools),
        custom_llm_provider=custom_llm_provider,
        min_token_count=_prompt_cache_min_tokens((deployment_model, cache_model), custom_llm_provider),
    )


def _fits_the_cache(
    cached_messages: Sequence[AllMessageValues],
    tools: object,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
) -> bool:
    return (
        custom_llm_provider == "gemini"
        or _cache_bytes_left(_VERTEX_CACHED_CONTENT_MAX_BYTES, cached_messages, (), tools) >= 0
    )


def _cached_contents_accepts(
    cached_messages: Sequence[AllMessageValues],
    model: str,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    cache_inlines: Callable[[RemoteMedia], bool],
    tools: object,
) -> bool:
    return (
        cached_messages_end_on_supported_turn(cached_messages)
        and _fits_the_cache(cached_messages, tools, custom_llm_provider)
        and not _links_web_media_gemini_fetches(cached_messages, model, custom_llm_provider, cache_inlines)
    )


def _context_caching_skip_reason(
    cached_messages: Sequence[AllMessageValues],
    tools: Sequence[ChatCompletionToolParam] | None,
    deployment_model: str,
    cache_model: str,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    cache_inlines: Callable[[RemoteMedia], bool],
) -> str | None:
    for model in (cache_model, deployment_model):
        if not gemini_creates_explicit_context_caches(model, custom_llm_provider):
            return f"Vertex AI context caching: {model} caches implicitly and rejects cachedContents."
    if not cached_messages_end_on_supported_turn(cached_messages):
        return (
            "Vertex AI context caching: cached message block ends on a model turn once "
            "system messages are extracted, which the cachedContents API rejects."
        )
    if _links_web_media_gemini_fetches(cached_messages, cache_model, custom_llm_provider, cache_inlines):
        return (
            "Vertex AI context caching: a cached turn links web media that Gemini fetches itself, which the "
            "cachedContents API does not take."
        )
    if not _clears_the_cache_floor(cached_messages, tools, deployment_model, cache_model, custom_llm_provider):
        min_tokens: Final = _prompt_cache_min_tokens((deployment_model, cache_model), custom_llm_provider)
        return f"Vertex AI context caching: cached content is below minimum token count ({min_tokens})."
    return None


def _reject_system_message_videos_gemini_would_drop(
    messages: Sequence[AllMessageValues],
    supports_system_message: bool,
    drop_params: bool,
    model: str,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
) -> None:
    if supports_system_message:
        reject_system_message_videos(messages, drop_params, model, custom_llm_provider)


class ContextCachingEndpoints(VertexBase):
    """
    Covers context caching endpoints for Vertex AI + Google AI Studio

    v0: covers Google AI Studio
    """

    def __init__(self, known_caches: KnownCachedContents = known_cached_contents) -> None:
        super().__init__()
        self._known_caches: Final = known_caches

    def _get_token_and_url_context_caching(
        self,
        gemini_api_key: str | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
        api_base: str | None,
        vertex_project: str | None,
        vertex_location: str | None,
        vertex_auth_header: str | None,
        model: str | None = None,
    ) -> tuple[str | None, str]:
        """
        Internal function. Returns the token and url for the call.

        Handles logic if it's google ai studio vs. vertex ai.

        Returns
            token, url
        """
        auth_header: str | None
        if custom_llm_provider == "gemini":
            auth_header = {"x-goog-api-key": gemini_api_key}
            endpoint = "cachedContents"
            url = f"https://generativelanguage.googleapis.com/v1beta/{endpoint}"
        elif custom_llm_provider == "vertex_ai":
            auth_header = vertex_auth_header
            endpoint = "cachedContents"
            base_url = get_vertex_base_url(vertex_location)
            url = f"{base_url}/v1/projects/{vertex_project}/locations/{vertex_location}/{endpoint}"
        else:
            auth_header = vertex_auth_header
            endpoint = "cachedContents"
            base_url = get_vertex_base_url(vertex_location)
            url = f"{base_url}/v1beta1/projects/{vertex_project}/locations/{vertex_location}/{endpoint}"

        return self._check_custom_proxy(
            api_base=api_base,
            custom_llm_provider=custom_llm_provider,
            gemini_api_key=gemini_api_key,
            endpoint=endpoint,
            stream=None,
            auth_header=auth_header,
            url=url,
            model=model,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_api_version=("v1beta1" if custom_llm_provider == "vertex_ai_beta" else "v1"),
            collection_endpoint=True,
        )

    def check_cache(
        self,
        cache_key: str,
        client: HTTPHandler,
        headers: dict[str, str],  # mutable-ok: passed through to the HTTP client, which takes a dict
        api_key: str,
        api_base: str | None,
        logging_obj: Logging,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
        vertex_project: str | None,
        vertex_location: str | None,
        vertex_auth_header: str | None,
        model: str | None = None,
    ) -> str | None:
        """
        Checks if content already cached.

        Currently, checks cache list, for cache key == displayName, since Google doesn't let us set the name of the cache (their API docs are out of sync with actual implementation).

        Returns
        - cached_content_name - str - cached content name stored on google. (if found.)
        OR
        - None
        """

        _, base_url = self._get_token_and_url_context_caching(
            gemini_api_key=api_key,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_auth_header=vertex_auth_header,
            model=model,
        )
        scope: Final = KnownCachedContents.scope(
            base_url, custom_llm_provider, headers, vertex_project=vertex_project, vertex_location=vertex_location
        )
        known_name: Final = self._known_caches.get(scope, cache_key)
        if known_name is not None:
            return known_name

        page_token: str | None = None

        # Iterate through all pages
        for _ in range(MAX_PAGINATION_PAGES):
            # Build URL with pagination token if present
            if page_token:
                separator = "&" if "?" in base_url else "?"
                url = f"{base_url}{separator}pageToken={page_token}"
            else:
                url = base_url

            try:
                ## LOGGING
                logging_obj.pre_call(
                    input="",
                    api_key="",
                    additional_args={
                        "complete_input_dict": {},
                        "api_base": url,
                        "headers": headers,
                    },
                )

                resp = client.get(url=url, headers=headers)
                resp.raise_for_status()
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 403:
                    return None
                if e.response.status_code == 404 and custom_llm_provider == "gemini":
                    raise _CachedContentsNotServedError(status_code=404, message=e.response.text)
                raise VertexAIError(status_code=e.response.status_code, message=e.response.text)
            except Exception as e:
                raise VertexAIError(status_code=500, message=str(e))

            raw_response = _CachedContentListBodyRoot.model_validate(resp.json()).root
            logging_obj.post_call(original_response=raw_response)

            if "cachedContents" not in raw_response:
                return None

            # Check current page for matching cache_key
            for cached_item in raw_response["cachedContents"]:
                display_name = cached_item.get("displayName")
                if display_name is None or display_name != cache_key:
                    continue
                expire_time = cached_item.get("expireTime")
                if not self._known_caches.has_not_expired(expire_time):
                    continue
                name = cached_item.get("name")
                self._known_caches.remember(scope, cache_key, name, expire_time)
                return name

            # Check if there are more pages
            page_token = raw_response.get("nextPageToken")
            if not page_token:
                # No more pages, cache not found
                break

        return None

    async def async_check_cache(
        self,
        cache_key: str,
        client: AsyncHTTPHandler,
        headers: dict[str, str],  # mutable-ok: passed through to the HTTP client, which takes a dict
        api_key: str,
        api_base: str | None,
        logging_obj: Logging,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
        vertex_project: str | None,
        vertex_location: str | None,
        vertex_auth_header: str | None,
        model: str | None = None,
    ) -> str | None:
        """
        Checks if content already cached.

        Currently, checks cache list, for cache key == displayName, since Google doesn't let us set the name of the cache (their API docs are out of sync with actual implementation).

        Returns
        - cached_content_name - str - cached content name stored on google. (if found.)
        OR
        - None
        """

        _, base_url = self._get_token_and_url_context_caching(
            gemini_api_key=api_key,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_auth_header=vertex_auth_header,
            model=model,
        )
        scope: Final = KnownCachedContents.scope(
            base_url, custom_llm_provider, headers, vertex_project=vertex_project, vertex_location=vertex_location
        )
        known_name: Final = self._known_caches.get(scope, cache_key)
        if known_name is not None:
            return known_name

        page_token: str | None = None

        # Iterate through all pages
        for _ in range(MAX_PAGINATION_PAGES):
            # Build URL with pagination token if present
            if page_token:
                separator = "&" if "?" in base_url else "?"
                url = f"{base_url}{separator}pageToken={page_token}"
            else:
                url = base_url

            try:
                ## LOGGING
                logging_obj.pre_call(
                    input="",
                    api_key="",
                    additional_args={
                        "complete_input_dict": {},
                        "api_base": url,
                        "headers": headers,
                    },
                )

                resp = await client.get(url=url, headers=headers)
                resp.raise_for_status()
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 403:
                    return None
                if e.response.status_code == 404 and custom_llm_provider == "gemini":
                    raise _CachedContentsNotServedError(status_code=404, message=e.response.text)
                raise VertexAIError(status_code=e.response.status_code, message=e.response.text)
            except Exception as e:
                raise VertexAIError(status_code=500, message=str(e))

            raw_response = _CachedContentListBodyRoot.model_validate(resp.json()).root
            logging_obj.post_call(original_response=raw_response)

            if "cachedContents" not in raw_response:
                return None

            # Check current page for matching cache_key
            for cached_item in raw_response["cachedContents"]:
                display_name = cached_item.get("displayName")
                if display_name is None or display_name != cache_key:
                    continue
                expire_time = cached_item.get("expireTime")
                if not self._known_caches.has_not_expired(expire_time):
                    continue
                name = cached_item.get("name")
                self._known_caches.remember(scope, cache_key, name, expire_time)
                return name

            # Check if there are more pages
            page_token = raw_response.get("nextPageToken")
            if not page_token:
                # No more pages, cache not found
                break

        return None

    def check_and_create_cache(
        self,
        messages: list[AllMessageValues],  # receives openai format messages
        optional_params: dict,  # cache the tools if present, in case cache content exists in messages
        api_key: str,
        api_base: str | None,
        model: str,
        client: HTTPHandler | None,
        timeout: float | httpx.Timeout | None,
        logging_obj: Logging,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
        vertex_project: str | None,
        vertex_location: str | None,
        vertex_auth_header: str | None,
        extra_headers: Mapping[str, str] | None = None,
        cached_content: str | None = None,
        context_caching: bool = True,
        drop_params: bool = False,
        litellm_params: Mapping[str, object] | None = None,
        downloads_web_media_gemini_fetches: bool = True,
    ) -> tuple[list[AllMessageValues], dict[str, object], str | None]:
        """
        Receives
        - messages: List of dict - messages in the openai format

        Returns
        - messages - List[dict] - filtered list of messages in the openai format.
        - cached_content - str - the cache content id, to be passed in the gemini request body

        Follows - https://ai.google.dev/api/caching#request-body
        """
        if cached_content is not None or not context_caching:
            return messages, optional_params, cached_content

        supports_system_message: Final = get_supports_system_message(
            model=model, custom_llm_provider=custom_llm_provider
        )
        target: Final = _cache_target(custom_llm_provider, api_base, model, vertex_project, vertex_location)
        tools: Final = optional_params.get("tools")
        tool_choice: Final = optional_params.get("tool_choice")
        cache_inlines: Final = _cache_inlines(custom_llm_provider, downloads_web_media_gemini_fetches)
        cached_messages, non_cached_messages = separate_cached_messages(
            messages=messages,
            cache_accepts=partial(
                _cached_contents_accepts,
                model=target.model,
                custom_llm_provider=custom_llm_provider,
                cache_inlines=cache_inlines,
                tools=tools,
            ),
            supports_system_message=supports_system_message,
        )

        if len(cached_messages) == 0:
            return messages, optional_params, None

        skip_reason: Final = _context_caching_skip_reason(
            cached_messages, tools, model, target.model, custom_llm_provider, cache_inlines
        )
        if skip_reason is not None:
            verbose_logger.debug("%s Skipping context caching.", skip_reason)
            return messages, optional_params, None
        reject_unusable_tool_call_arguments(cached_messages, target.model, custom_llm_provider, drop_params)
        _reject_system_message_videos_gemini_would_drop(
            messages, supports_system_message, drop_params, model, custom_llm_provider
        )

        ## AUTHORIZATION ##
        token, url = self._get_token_and_url_context_caching(
            gemini_api_key=api_key,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
            vertex_project=target.project,
            vertex_location=target.location,
            vertex_auth_header=vertex_auth_header,
            model=target.model,
        )

        headers: Final = _cache_request_headers(token, extra_headers)

        http_client: Final = client if isinstance(client, HTTPHandler) else _sync_cache_client(timeout)

        without_web_media_downloads: Final = partial(
            self.check_and_create_cache,
            messages=messages,
            optional_params=optional_params,
            api_key=api_key,
            api_base=api_base,
            model=model,
            client=http_client,
            timeout=timeout,
            logging_obj=logging_obj,
            custom_llm_provider=custom_llm_provider,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_auth_header=vertex_auth_header,
            extra_headers=extra_headers,
            drop_params=drop_params,
            litellm_params=litellm_params,
            downloads_web_media_gemini_fetches=False,
        )

        ## CHECK IF CACHED ALREADY
        ttl: Final = cached_block_ttl(messages)
        generated_cache_key, fallback_key = _cache_and_fallback_keys(
            cached_messages, ttl, tools, tool_choice, target.model, custom_llm_provider, cache_inlines
        )
        scope: Final = KnownCachedContents.scope(
            url, custom_llm_provider, headers, vertex_project=target.project, vertex_location=target.location
        )
        if downloads_web_media_gemini_fetches and not self._known_caches.claims_cache_lookup(scope, fallback_key):
            return without_web_media_downloads()
        try:
            google_cache_name: Final = self.check_cache(
                cache_key=generated_cache_key,
                client=http_client,
                headers=headers,
                api_key=api_key,
                api_base=api_base,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                vertex_project=target.project,
                vertex_location=target.location,
                vertex_auth_header=vertex_auth_header,
                model=target.model,
            )
        except _CachedContentsNotServedError:
            verbose_logger.debug("Gemini context caching: %s answers 404. Skipping context caching.", url)
            return messages, optional_params, None
        if google_cache_name:
            self._known_caches.forget_fallback(scope, fallback_key)
        elif downloads_web_media_gemini_fetches and self._known_caches.falls_back(scope, fallback_key):
            return without_web_media_downloads()

        def create_cache() -> str | None:
            inlined_turns: Final = _inline_cached_turns(
                cached_messages,
                target.model,
                custom_llm_provider,
                cache_inlines,
                tools,  # pyright: ignore[reportUnknownArgumentType]  # optional_params is an untyped dict
                timeout,
            )

            ## TRANSFORM REQUEST
            cached_content_request_body: Final = transform_openai_messages_to_gemini_context_caching(
                model=target.model,
                messages=list(inlined_turns),
                cache_key=generated_cache_key,
                ttl=ttl,
                custom_llm_provider=custom_llm_provider,
                vertex_project=target.project,
                vertex_location=target.location,
                drop_params=drop_params,
                litellm_params=litellm_params,
            )

            cached_content_request_body["tools"] = tools
            if tool_choice is not None:
                cached_content_request_body["toolConfig"] = tool_choice

            ## LOGGING
            logging_obj.pre_call(
                input=messages,
                api_key="",
                additional_args={
                    "complete_input_dict": cached_content_request_body,
                    "api_base": url,
                    "headers": headers,
                },
            )

            with _cache_create_failures(
                partial(_carries_cache_downloads, cached_messages, target.model, custom_llm_provider, cache_inlines)
            ):
                response: Final = http_client.post(
                    url=url,
                    headers=headers,
                    json=cached_content_request_body,
                )
                response.raise_for_status()

            raw_response_cached: Final = _CreatedCachedContentRoot.model_validate(response.json()).root
            _record_cache_creation_tokens(logging_obj, raw_response_cached)
            self._known_caches.remember(
                scope, generated_cache_key, raw_response_cached.get("name"), raw_response_cached.get("expireTime")
            )
            return raw_response_cached.get("name")

        try:
            cache_name: Final = google_cache_name or create_cache()
        except _CacheCannotDownloadWebMediaError as error:
            _warn_cache_fallback(error)
            self._known_caches.remember_fallback(scope, fallback_key, _fallback_seconds(ttl))
            return without_web_media_downloads()
        for tool_param in _TOOL_PARAMS:
            optional_params.pop(tool_param, None)
        return non_cached_messages, optional_params, cache_name

    async def async_check_and_create_cache(
        self,
        messages: list[AllMessageValues],  # receives openai format messages
        optional_params: dict,  # cache the tools if present, in case cache content exists in messages
        api_key: str,
        api_base: str | None,
        model: str,
        client: AsyncHTTPHandler | None,
        timeout: float | httpx.Timeout | None,
        logging_obj: Logging,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
        vertex_project: str | None,
        vertex_location: str | None,
        vertex_auth_header: str | None,
        extra_headers: Mapping[str, str] | None = None,
        cached_content: str | None = None,
        context_caching: bool = True,
        drop_params: bool = False,
        litellm_params: Mapping[str, object] | None = None,
        downloads_web_media_gemini_fetches: bool = True,
    ) -> tuple[list[AllMessageValues], dict[str, object], str | None]:
        """
        Receives
        - messages: List of dict - messages in the openai format

        Returns
        - messages - List[dict] - filtered list of messages in the openai format.
        - cached_content - str - the cache content id, to be passed in the gemini request body

        Follows - https://ai.google.dev/api/caching#request-body
        """
        if cached_content is not None or not context_caching:
            return messages, optional_params, cached_content

        supports_system_message: Final = get_supports_system_message(
            model=model, custom_llm_provider=custom_llm_provider
        )
        target: Final = _cache_target(custom_llm_provider, api_base, model, vertex_project, vertex_location)
        tools: Final = optional_params.get("tools")
        tool_choice: Final = optional_params.get("tool_choice")
        cache_inlines: Final = _cache_inlines(custom_llm_provider, downloads_web_media_gemini_fetches)
        cached_messages, non_cached_messages = separate_cached_messages(
            messages=messages,
            cache_accepts=partial(
                _cached_contents_accepts,
                model=target.model,
                custom_llm_provider=custom_llm_provider,
                cache_inlines=cache_inlines,
                tools=tools,
            ),
            supports_system_message=supports_system_message,
        )

        if len(cached_messages) == 0:
            return messages, optional_params, None

        skip_reason: Final = _context_caching_skip_reason(
            cached_messages, tools, model, target.model, custom_llm_provider, cache_inlines
        )
        if skip_reason is not None:
            verbose_logger.debug("%s Skipping context caching.", skip_reason)
            return messages, optional_params, None
        reject_unusable_tool_call_arguments(cached_messages, target.model, custom_llm_provider, drop_params)
        _reject_system_message_videos_gemini_would_drop(
            messages, supports_system_message, drop_params, model, custom_llm_provider
        )

        ## AUTHORIZATION ##
        token, url = self._get_token_and_url_context_caching(
            gemini_api_key=api_key,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
            vertex_project=target.project,
            vertex_location=target.location,
            vertex_auth_header=vertex_auth_header,
            model=target.model,
        )

        headers: Final = _cache_request_headers(token, extra_headers)

        http_client: Final = (
            client
            if isinstance(client, AsyncHTTPHandler)
            else get_async_httpx_client(params={"timeout": timeout}, llm_provider=litellm.LlmProviders.VERTEX_AI)
        )

        ## CHECK IF CACHED ALREADY
        ttl: Final = cached_block_ttl(messages)
        generated_cache_key, fallback_key = _cache_and_fallback_keys(
            cached_messages, ttl, tools, tool_choice, target.model, custom_llm_provider, cache_inlines
        )
        scope: Final = KnownCachedContents.scope(
            url, custom_llm_provider, headers, vertex_project=target.project, vertex_location=target.location
        )

        async def create_cache() -> str | None:
            ## TRANSFORM REQUEST
            inlined_turns: Final = list(
                await _async_inline_cached_turns(
                    cached_messages,
                    target.model,
                    custom_llm_provider,
                    cache_inlines,
                    tools,  # pyright: ignore[reportUnknownArgumentType]  # optional_params is an untyped dict
                    timeout,
                )
            )
            transform: Final = partial(
                transform_openai_messages_to_gemini_context_caching,
                model=target.model,
                messages=inlined_turns,
                cache_key=generated_cache_key,
                ttl=ttl,
                custom_llm_provider=custom_llm_provider,
                vertex_project=target.project,
                vertex_location=target.location,
                drop_params=drop_params,
                litellm_params=litellm_params,
            )
            cached_content_request_body: Final = (
                await asyncify(transform)()
                if openai_messages_may_need_sync_media_fetch(inlined_turns, custom_llm_provider, target.model)
                else transform()
            )

            cached_content_request_body["tools"] = tools
            if tool_choice is not None:
                cached_content_request_body["toolConfig"] = tool_choice

            ## LOGGING
            logging_obj.pre_call(
                input=messages,
                api_key="",
                additional_args={
                    "complete_input_dict": cached_content_request_body,
                    "api_base": url,
                    "headers": headers,
                },
            )

            with _cache_create_failures(
                partial(_carries_cache_downloads, cached_messages, target.model, custom_llm_provider, cache_inlines)
            ):
                response: Final = await http_client.post(
                    url=url,
                    headers=headers,
                    json=cached_content_request_body,
                )
                response.raise_for_status()

            raw_response_cached: Final = _CreatedCachedContentRoot.model_validate(response.json()).root
            _record_cache_creation_tokens(logging_obj, raw_response_cached)
            self._known_caches.remember(
                scope, generated_cache_key, raw_response_cached.get("name"), raw_response_cached.get("expireTime")
            )
            return raw_response_cached.get("name")

        async def lookup_or_create() -> str | None:
            if downloads_web_media_gemini_fetches and not self._known_caches.claims_cache_lookup(scope, fallback_key):
                raise _CacheCannotDownloadWebMediaError("An earlier request could not download this web media.")
            google_cache_name: Final = await self.async_check_cache(
                cache_key=generated_cache_key,
                client=http_client,
                headers=headers,
                api_key=api_key,
                api_base=api_base,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                vertex_project=target.project,
                vertex_location=target.location,
                vertex_auth_header=vertex_auth_header,
                model=target.model,
            )

            if google_cache_name:
                self._known_caches.forget_fallback(scope, fallback_key)
                return google_cache_name
            if downloads_web_media_gemini_fetches and self._known_caches.falls_back(scope, fallback_key):
                raise _CacheCannotDownloadWebMediaError("An earlier request could not download this web media.")
            try:
                return await create_cache()
            except _CacheCannotDownloadWebMediaError as error:
                _warn_cache_fallback(error)
                self._known_caches.remember_fallback(scope, fallback_key, _fallback_seconds(ttl))
                raise

        try:
            cache_name: Final = await self._known_caches.single_flight(
                scope, generated_cache_key, lookup_or_create, _wait_seconds(timeout)
            )
        except _CachedContentsNotServedError:
            verbose_logger.debug("Gemini context caching: %s answers 404. Skipping context caching.", url)
            return messages, optional_params, None
        except _CacheCannotDownloadWebMediaError:
            return await self.async_check_and_create_cache(
                messages=messages,
                optional_params=optional_params,
                api_key=api_key,
                api_base=api_base,
                model=model,
                client=http_client,
                timeout=timeout,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                vertex_project=vertex_project,
                vertex_location=vertex_location,
                vertex_auth_header=vertex_auth_header,
                extra_headers=extra_headers,
                drop_params=drop_params,
                litellm_params=litellm_params,
                downloads_web_media_gemini_fetches=False,
            )
        for tool_param in _TOOL_PARAMS:
            optional_params.pop(tool_param, None)
        return non_cached_messages, optional_params, cache_name

    def get_cache(self):
        pass

    async def async_get_cache(self):
        pass
