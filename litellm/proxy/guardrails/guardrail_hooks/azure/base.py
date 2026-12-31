import asyncio
import bisect
import functools
import itertools
import operator
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import cache
from typing import Any, Final, TypeAlias, cast
from urllib.parse import urlparse

import httpx
from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    get_last_user_message,
)
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.secret_managers.get_azure_ad_token_provider import (
    get_azure_ad_token_provider,
)
from litellm.types.llms.openai import AllMessageValues, ResponseInputParam
from litellm.types.utils import CallTypes, CallTypesLiteral

# Azure Content Safety APIs accept at most 10,000 UTF-16 code units of text per request.
AZURE_CONTENT_SAFETY_MAX_TEXT_LENGTH: Final = 10000

# Azure Content Safety bills text in 1,000-character "text records"; a submitted
# chunk of N characters consumes ceil(N / 1000) text records.
AZURE_CONTENT_SAFETY_TEXT_RECORD_LENGTH: Final = 1000

AZURE_CONTENT_SAFETY_DEFAULT_API_VERSION: Final = "2024-09-01"
JAVELIN_API_VERSION_STORED_BY_OLDER_RELEASES: Final = "v1"

RESPONSES_API_CALL_TYPES: Final = frozenset({CallTypes.responses, CallTypes.aresponses})

_RESPONSES_API_CALL_TYPES: Final = RESPONSES_API_CALL_TYPES
_DECODED_JSON: Final = TypeAdapter(object)


def utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _utf16_width(char: str) -> int:
    return 2 if ord(char) > 0xFFFF else 1


def _next_chunk_start(start: int, _: object, unit_offsets: Sequence[int], max_length: int) -> int:
    return max(bisect.bisect_right(unit_offsets, unit_offsets[start] + max_length) - 1, start + 1)


def _pack(parts: Sequence[str], widths: Iterable[int], max_length: int) -> tuple[str, ...]:
    unit_offsets: Final = tuple(itertools.accumulate(widths, initial=0))
    next_start: Final = functools.partial(_next_chunk_start, unit_offsets=unit_offsets, max_length=max_length)
    starts: Final = itertools.takewhile(
        functools.partial(operator.gt, len(parts)), itertools.accumulate(itertools.repeat(None), next_start, initial=0)
    )
    return tuple("".join(parts[begin:stop]) for begin, stop in itertools.pairwise((*starts, len(parts))))


def _next_token_start(start: int, _: object, token: str, max_length: int) -> int:
    # A chunk holds at most max_length characters, so offsets over that window are enough and
    # memory stays bounded by max_length however long the word is.
    window_offsets: Final = tuple(itertools.accumulate(map(_utf16_width, token[start : start + max_length]), initial=0))
    return start + max(bisect.bisect_right(window_offsets, max_length) - 1, 1)


def _split_token(token: str, max_length: int) -> tuple[str, ...]:
    if utf16_length(token) == len(token):
        return tuple(token[offset : offset + max_length] for offset in range(0, len(token), max_length))
    next_start: Final = functools.partial(_next_token_start, token=token, max_length=max_length)
    starts: Final = itertools.takewhile(
        functools.partial(operator.gt, len(token)), itertools.accumulate(itertools.repeat(None), next_start, initial=0)
    )
    return tuple(token[begin:stop] for begin, stop in itertools.pairwise((*starts, len(token))))


def _bounded_tokens(tokens: Iterable[str], max_length: int, measure: Callable[[str], int]) -> Iterator[str]:
    for token in tokens:
        yield from ((token,) if measure(token) <= max_length else _split_token(token, max_length))


def resolve_content_safety_api_version(configured: str | None) -> str:
    if not configured or configured == JAVELIN_API_VERSION_STORED_BY_OLDER_RELEASES:
        return AZURE_CONTENT_SAFETY_DEFAULT_API_VERSION
    return configured


AZURE_CONTENT_SAFETY_ENTRA_SCOPE: Final = "https://cognitiveservices.azure.com/.default"

AZURE_CONTENT_SAFETY_ENTRA_HOST_SUFFIXES: Final = (
    ".cognitiveservices.azure.com",
    ".cognitiveservices.azure.us",
    ".cognitiveservices.azure.cn",
    ".services.ai.azure.com",
)


def _assert_entra_destination_is_azure(api_base: str) -> None:
    """An Entra token is scoped to every Cognitive Services resource the identity can reach,
    not to one resource, so it is only ever sent to an Azure endpoint over TLS. Entra also
    requires the resource's custom subdomain, so any other host is not a valid destination."""
    parsed: Final = urlparse(api_base)
    host: Final = (parsed.hostname or "").lower()
    has_userinfo: Final = "@" in parsed.netloc
    if parsed.scheme == "https" and not has_userinfo and host.endswith(AZURE_CONTENT_SAFETY_ENTRA_HOST_SUFFIXES):
        return
    raise ValueError(
        f"Azure Content Safety: refusing to send a Microsoft Entra token to api_base {api_base!r}. "
        "Entra authentication needs the resource's HTTPS custom subdomain endpoint, for example "
        "https://your-resource.cognitiveservices.azure.com. Set api_key to reach any other host"
    )


def _entra_scope() -> str:
    return os.environ.get("AZURE_SCOPE") or AZURE_CONTENT_SAFETY_ENTRA_SCOPE


@cache
def _default_entra_token_provider(scope: str) -> Callable[[], str]:
    """Entra token provider for the Content Safety data plane, one credential per process and scope."""
    try:
        return get_azure_ad_token_provider(azure_scope=scope)
    except ImportError as e:
        raise ValueError(
            "Azure Content Safety: api_key is not set and azure-identity is not installed. "
            "Set api_key, or install azure-identity to authenticate with Microsoft Entra ID"
        ) from e
    except Exception as e:
        verbose_proxy_logger.exception("Azure Content Safety: building the Entra credential failed")
        raise ValueError(
            "Azure Content Safety: api_key is not set and the Azure credential environment could not "
            f"build a Microsoft Entra credential ({type(e).__name__}). Set api_key, or fix the AZURE_* "
            "credential variables"
        ) from e


_EntraMintKey: TypeAlias = tuple[asyncio.AbstractEventLoop, Callable[[], str]]
_entra_mints_in_flight: Final[dict[_EntraMintKey, asyncio.Future[str]]] = {}  # mutable-ok: in-flight mints per loop


def _forget_entra_mint(key: _EntraMintKey, mint: asyncio.Future[str]) -> None:
    _entra_mints_in_flight.pop(key, None)
    if not mint.cancelled():
        mint.exception()


async def _mint_entra_token(minter: Callable[[], str]) -> str:
    """Requests waiting on the same token provider share one worker thread. A credential chain
    with no usable identity takes tens of seconds to fail, and a thread held per waiting request
    empties the default executor that every chat completion also runs on."""
    key: Final = (asyncio.get_running_loop(), minter)
    in_flight: Final = _entra_mints_in_flight.get(key)
    if in_flight is not None:
        return await asyncio.shield(in_flight)
    mint: Final = asyncio.ensure_future(asyncio.to_thread(minter))
    _entra_mints_in_flight[key] = mint
    mint.add_done_callback(lambda done: _forget_entra_mint(key, done))
    return await asyncio.shield(mint)


class AzureGuardrailBase:
    """
    Base class for Azure guardrails.

    Provides shared initialisation (API credentials, HTTP client) and
    utilities (text splitting, authenticated POST) used by all Azure
    Content Safety guardrails.
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        entra_token_provider: Callable[[], str] | None = None,
        **kwargs: Any,
    ):
        if not api_base:
            raise ValueError("Azure Content Safety: api_base is required")
        # Forward remaining kwargs to the next class in the MRO
        # (typically CustomGuardrail).
        super().__init__(**kwargs)

        self.timeout: float | httpx.Timeout | None
        self.async_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)
        self.api_key = api_key
        self.api_base = api_base
        self.api_version: str | None = kwargs.get("api_version")
        if not api_key:
            _assert_entra_destination_is_azure(api_base)
            if entra_token_provider is None:
                _default_entra_token_provider(_entra_scope())
        self._entra_token_provider: Final = entra_token_provider

    async def _auth_header(self) -> tuple[str, str]:
        """Credential header name and value for a single request.

        Azure Content Safety accepts an API key or a Microsoft Entra token and rejects each
        on the other's header, so exactly one is sent.
        """
        if self.api_key:
            return ("Ocp-Apim-Subscription-Key", self.api_key)

        _assert_entra_destination_is_azure(self.api_base)
        minter: Final = self._entra_token_provider or _default_entra_token_provider(_entra_scope())
        try:
            token: Final = await _mint_entra_token(minter)
        except Exception as e:
            verbose_proxy_logger.exception("Azure Content Safety: Entra token request failed")
            raise ValueError(
                "Azure Content Safety: no credential available. Set api_key, or configure an Entra "
                "identity (AZURE_CLIENT_ID / AZURE_CLIENT_SECRET / AZURE_TENANT_ID, workload identity, "
                "managed identity, or az login) holding the Cognitive Services User role on the resource"
            ) from e
        return ("Authorization", f"Bearer {token}")

    async def _post_to_content_safety(self, endpoint_path: str, request_body: dict[str, object]) -> object:
        """POST to an Azure Content Safety endpoint with standard auth headers.

        Args:
            endpoint_path: The API action, e.g. ``"text:shieldPrompt"`` or
                ``"text:analyze"``.
            request_body: JSON-serialisable request payload.

        Returns:
            Parsed JSON response dict.
        """
        api_version: Final = resolve_content_safety_api_version(self.api_version)
        url: Final = f"{self.api_base}/contentsafety/{endpoint_path}?api-version={api_version}"
        auth_name, auth_value = await self._auth_header()
        headers: Final = {
            auth_name: auth_value,
            "Content-Type": "application/json",
        }

        verbose_proxy_logger.debug("Azure Content Safety request [%s]: %s", endpoint_path, request_body)
        response: Final = await self.async_handler.post(
            url=url,
            headers=headers,
            json=request_body,
            timeout=self.timeout,
        )
        response_json: Final = _DECODED_JSON.validate_python(response.json())
        verbose_proxy_logger.debug("Azure Content Safety response [%s]: %s", endpoint_path, response_json)
        return response_json

    @staticmethod
    def split_text_by_words(text: str, max_length: int) -> list[str]:
        """
        Split text into chunks at word boundaries without breaking words.

        Always returns at least one chunk.  Short text (≤ max_length) is
        returned as a single-element list so callers can use a uniform
        loop without branching on length.

        Args:
            text: The text to split
            max_length: Maximum length of each chunk in UTF-16 code units, the unit Azure counts its limit in

        Returns:
            List of text chunks, each not exceeding max_length
        """
        text_length: Final = utf16_length(text)
        if text_length <= max_length:
            return [text]

        measure: Final[Callable[[str], int]] = len if text_length == len(text) else utf16_length
        tokens: Final = tuple(re.findall(r"\S+|\s+", text))
        bounded: Final = (
            tokens if max(map(measure, tokens)) <= max_length else tuple(_bounded_tokens(tokens, max_length, measure))
        )
        return list(_pack(bounded, map(measure, bounded), max_length))

    def get_user_prompt(self, messages: list[AllMessageValues]) -> str | None:
        """
        Get the last consecutive block of messages from the user.

        Example:
        messages = [
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I'm good, thank you!"},
            {"role": "user", "content": "What is the weather in Tokyo?"},
        ]
        get_user_prompt(messages) -> "What is the weather in Tokyo?"
        """
        return get_last_user_message(messages)

    def get_user_prompt_from_request(self, data: Mapping[str, object], call_type: CallTypesLiteral) -> str | None:
        if call_type in RESPONSES_API_CALL_TYPES:
            responses_input: Final = data.get("input")
            if not isinstance(responses_input, (str, list)):
                return None
            validated_input: Final = cast(ResponseInputParam, responses_input)  # cast-ok: narrowed to str | list
            return get_last_user_message(ResponsesAPIRequestUtils.responses_input_to_chat_messages(validated_input))

        messages: Final = data.get("messages")
        if messages is None:
            return None
        return self.get_user_prompt(cast(list[AllMessageValues], messages))  # cast-ok: sequence of request messages
