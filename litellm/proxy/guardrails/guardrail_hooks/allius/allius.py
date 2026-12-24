"""Allius guardrail: reversible PII redaction.

Before the call, the Allius API swaps names, emails, phone numbers, addresses,
card, bank and ID numbers in the request for realistic stand-ins (a name stays
a name), so the model's answer still reads naturally. After the call, the
stand-ins in the reply are swapped back on this proxy from a map kept in its
memory for that call only. The reply is never sent to Allius, and Allius keeps
no copy of the map.

Docs: https://allius.app/developers/docs
"""

import os
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, Literal

import httpx
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail, log_guardrail_information
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import GenericGuardrailAPIInputs

from .restore import build_table, restore

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.guardrails.guardrail_hooks.allius import AlliusGuardrailConfigModel

DEFAULT_ALLIUS_API_BASE: Final = "https://allius.app/v1"
GUARDRAIL_NAME: Final = "allius"
SUPPORTED_EVENT_HOOKS: Final = (
    GuardrailEventHooks.pre_call,
    GuardrailEventHooks.during_call,
    GuardrailEventHooks.post_call,
)
MAP_KEY_METADATA_FIELD: Final = "allius_map_key"
"""Request metadata holds only this random key. The map, which holds real values, stays in memory."""
_MAP_TTL_SECONDS: Final = 15 * 60
_MAX_TRACKED_CALLS: Final = 10_000


class _RedactResponse(TypedDict):
    text: str
    map: dict[str, str]


_REDACT_RESPONSE: Final = TypeAdapter(_RedactResponse)
_ERROR_BODY: Final = TypeAdapter(dict[str, object])


def _error_message(response: httpx.Response) -> str:
    try:
        body = _ERROR_BODY.validate_json(response.content)
    except ValidationError:
        return response.text[:200]
    error = body.get("error")
    if isinstance(error, Mapping):
        message = error.get("message")  # pyright: ignore[reportUnknownMemberType]  # JSON object
        return str(message) if message else str(error)
    return str(error or body)


class AlliusGuardrail(CustomGuardrail):
    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        allius_mode: Literal["general", "medical", "legal", "finance"] | None = None,
        allius_organisations: bool | None = None,
        allius_strict: bool | None = None,
        allius_restore_output: bool | None = True,
        async_handler: AsyncHTTPHandler | None = None,  # dependency-injected in tests; defaults to a real client
        **kwargs,  # kwargs-ok: passed straight through to CustomGuardrail.__init__
    ) -> None:
        self.api_key: Final = api_key or os.environ.get("ALLIUS_API_KEY")
        if not self.api_key:
            raise ValueError("Allius guardrail requires api_key, or the ALLIUS_API_KEY environment variable.")
        self.api_base: Final = (api_base or os.environ.get("ALLIUS_API_BASE") or DEFAULT_ALLIUS_API_BASE).rstrip("/")
        self.allius_mode: Final = allius_mode
        self.allius_organisations: Final = allius_organisations
        self.allius_strict: Final = allius_strict
        self.allius_restore_output: Final = allius_restore_output is not False
        self.async_handler: Final = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback
        )
        self._maps: Final = InMemoryCache(max_size_in_memory=_MAX_TRACKED_CALLS, default_ttl=_MAP_TTL_SECONDS)
        # Streamed chat replies are restored as they arrive. On a route that cannot carry a rewrite in its
        # stream the stand-ins reach the client unrestored, which shows a stand-in but leaks nothing.
        self.streaming_transform_mode: Final[Literal["block_only", "incremental_diff"]] = "incremental_diff"
        self.streaming_sampling_rate: Final = 1

        kwargs.setdefault("guardrail_name", GUARDRAIL_NAME)
        super().__init__(supported_event_hooks=[*SUPPORTED_EVENT_HOOKS], **kwargs)

    def _redact_options(self) -> dict[str, object]:
        options: Final[dict[str, object]] = {}
        if self.allius_mode is not None:
            options["mode"] = self.allius_mode
        if self.allius_organisations is not None:
            options["organisations"] = self.allius_organisations
        if self.allius_strict is not None:
            options["strict"] = self.allius_strict
        return options

    async def _redact(self, text: str, mapping: dict[str, str]) -> _RedactResponse:
        payload: Final[dict[str, object]] = {"text": text, **self._redact_options()}
        if mapping:
            # The same person keeps the same stand-in across every text in the request.
            payload["map"] = mapping
        try:
            response = await self.async_handler.post(
                url=f"{self.api_base}/redact",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}", "X-Allius-Source": "litellm"},
                timeout=self.timeout,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            status: Final = error.response.status_code
            # A 4xx other than auth or rate limiting is Allius refusing this text (strict mode); the rest
            # mean the text was never checked. Either way it is not sent on.
            refused: Final = 400 <= status < 500 and status not in (401, 403, 408, 429)
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                message=f"Allius {'refused the request' if refused else 'could not check the request'}: "
                f"{_error_message(error.response)}",
                blocked_content=refused,
            ) from error
        except httpx.HTTPError as error:
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                message=f"Allius could not check the request: {error}",
            ) from error
        try:
            return _REDACT_RESPONSE.validate_json(response.content)
        except ValidationError as error:
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                message="Allius returned an answer this guardrail could not read",
            ) from error

    def _map_key(self, request_data: dict[str, object], create: bool) -> str | None:
        metadata = request_data.get("metadata")
        if not isinstance(metadata, dict):
            if not create:
                return None
            metadata = {}
            request_data["metadata"] = metadata
        key = metadata.get(MAP_KEY_METADATA_FIELD)  # pyright: ignore[reportUnknownMemberType]  # request metadata is untyped JSON
        if isinstance(key, str):
            return key
        if not create:
            return None
        key = uuid.uuid4().hex
        metadata[MAP_KEY_METADATA_FIELD] = key
        return key

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = inputs.get("texts")
        if not texts:
            return inputs
        if input_type == "request":
            return await self._redact_request(inputs, texts, request_data)
        return self._restore_response(inputs, texts, request_data)

    async def _redact_request(
        self, inputs: GenericGuardrailAPIInputs, texts: list[str], request_data: dict[str, object]
    ) -> GenericGuardrailAPIInputs:
        key: Final = self._map_key(request_data, create=True)
        known = self._maps.get_cache(key) if key else None
        mapping: Final[dict[str, str]] = dict(known) if isinstance(known, dict) else {}
        redacted: Final[list[str]] = []
        for text in texts:
            if not text.strip():
                redacted.append(text)
                continue
            result = await self._redact(text, mapping)
            redacted.append(result["text"])
            mapping.update(result["map"])
        if key and mapping and self.allius_restore_output:
            self._maps.set_cache(key, mapping)
        verbose_proxy_logger.debug("Allius guardrail: replaced %d values in %d texts", len(mapping), len(texts))
        return {**inputs, "texts": redacted}

    def _restore_response(
        self, inputs: GenericGuardrailAPIInputs, texts: list[str], request_data: dict[str, object]
    ) -> GenericGuardrailAPIInputs:
        if not self.allius_restore_output:
            return inputs
        key: Final = self._map_key(request_data, create=False)
        mapping: Final = self._maps.get_cache(key) if key else None
        if not isinstance(mapping, dict) or not mapping:
            return inputs
        table: Final = build_table(mapping)
        restored: Final = [restore(text, table) for text in texts]
        return {
            **inputs,
            "texts": [r.text for r in restored],
            "stream_holdback_chars": [r.holdback for r in restored],
        }

    @classmethod
    def get_config_model(cls) -> "type[AlliusGuardrailConfigModel] | None":
        from litellm.types.proxy.guardrails.guardrail_hooks.allius import AlliusGuardrailConfigModel

        return AlliusGuardrailConfigModel
