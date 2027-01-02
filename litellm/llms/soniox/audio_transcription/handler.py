"""
Handler for Soniox async speech-to-text transcription.

Soniox's async transcription API requires multiple HTTP calls:
  1. (optional) POST /v1/files                      — upload a local audio file
  2.            POST /v1/transcriptions             — create a transcription job
  3.            GET  /v1/transcriptions/{id}        — poll until status == "completed"
  4.            GET  /v1/transcriptions/{id}/transcript — fetch the transcript
  5. (optional) DELETE /v1/transcriptions/{id}      — cleanup
  6. (optional) DELETE /v1/files/{id}               — cleanup

Because this does not fit the single-request shape of
`base_llm_http_handler.audio_transcriptions`, the dispatch in
`litellm.main.transcription()` routes Soniox requests directly to this
handler (analogous to the OpenAI / Azure transcription handlers).
"""

import asyncio
import math
import time
from collections.abc import Coroutine, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

import httpx2 as httpx
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.litellm_core_utils.audio_utils.utils import (
    get_audio_file_name,
    process_audio_file,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
    get_httpx_client,
)
from litellm.llms.soniox.audio_transcription.transformation import (
    SONIOX_HANDLER_ONLY_PARAMS,
    SonioxAudioTranscriptionConfig,
    SonioxInvalidFormParam,
    decode_soniox_form_params,
    raise_soniox_form_error,
    soniox_language_hints,
)
from litellm.llms.soniox.common_utils import (
    SONIOX_DEFAULT_CLEANUP,
    SONIOX_DEFAULT_MAX_POLL_ATTEMPTS,
    SONIOX_DEFAULT_POLL_INTERVAL,
    SONIOX_MAX_POLL_ATTEMPTS,
    SONIOX_MAX_POLL_INTERVAL,
    SONIOX_MIN_POLL_INTERVAL,
    SONIOX_SECRET_FIELDS,
    SonioxException,
    get_soniox_api_base,
)
from litellm.types.utils import FileTypes, TranscriptionResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import (
        Logging as LiteLLMLoggingObj,
    )
else:
    LiteLLMLoggingObj = Any


_CLEANUP_ENTRIES: Final = TypeAdapter(tuple[object, ...])
_NOT_FORWARDED_TO_SONIOX: Final[frozenset[str]] = frozenset(
    (*SONIOX_HANDLER_ONLY_PARAMS, "audio_url", "file_id", "response_format", "language")
)


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def _float_or_default(value: object, default: float) -> float:
    try:
        parsed: Final = float(str(value))
    except ValueError:
        return default
    return parsed if math.isfinite(parsed) else default


def _int_or_default(value: object, default: int) -> int:
    try:
        return int(value) if isinstance(value, (int, float)) else int(str(value))
    except (ValueError, OverflowError):
        return default


def _cleanup_targets(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,)
    return tuple(target for target in _CLEANUP_ENTRIES.validate_python(raw) if isinstance(target, str))


class _TranscriptionMeta(TypedDict, total=False):
    """Fields the handler reads from a Soniox transcription object."""

    status: ReadOnly[str]
    error_message: ReadOnly[str]
    error_type: ReadOnly[str]
    audio_duration_ms: ReadOnly[float]


class _IdentifiedResource(TypedDict):
    """Soniox create/upload response, carrying the new resource id."""

    id: ReadOnly[str]


class _SonioxErrorBody(TypedDict, total=False):
    """Fields the handler reads from a Soniox error response body."""

    error_message: ReadOnly[object]
    error: ReadOnly[object]


class _SonioxJsonView(TypedDict, total=False):
    """Typed reads of decoded Soniox JSON response bodies."""

    resource: ReadOnly[_IdentifiedResource]
    transcription: ReadOnly[_TranscriptionMeta]
    transcript: ReadOnly[Mapping[str, object]]
    error: ReadOnly[_SonioxErrorBody]


class _HandlerOptions(TypedDict):
    """Handler-only options pulled out of ``optional_params``."""

    poll_interval: ReadOnly[float]
    max_attempts: ReadOnly[int]
    cleanup: ReadOnly[Sequence[str]]
    filename_override: ReadOnly[str | None]
    audio_url: ReadOnly[str | None]
    file_id: ReadOnly[str | None]
    response_format: ReadOnly[str | None]


class SonioxAudioTranscriptionHandler:
    """Orchestrates the Soniox async transcription flow."""

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    def audio_transcriptions(
        self,
        model: str,
        audio_file: FileTypes | None,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        model_response: TranscriptionResponse,
        timeout: float,
        max_retries: int,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str | None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        atranscription: bool = False,
        headers: dict[str, str] | None = None,
        provider_config: SonioxAudioTranscriptionConfig | None = None,
    ) -> TranscriptionResponse | Coroutine[object, object, TranscriptionResponse]:
        """Sync/async dispatch for Soniox transcription requests.

        Note: ``max_retries`` is accepted for signature compatibility with
        ``litellm.transcription`` but is **not yet implemented** for the Soniox
        async pipeline. Transient HTTP failures during upload, create, poll,
        or fetch will surface immediately. Wrap calls with the standard
        ``litellm.Router`` / ``num_retries`` mechanism for retry behaviour.
        """
        config: Final = provider_config or SonioxAudioTranscriptionConfig()

        if atranscription is True:
            return self._async_audio_transcriptions(
                model=model,
                audio_file=audio_file,
                optional_params=optional_params,
                litellm_params=litellm_params,
                model_response=model_response,
                timeout=timeout,
                logging_obj=logging_obj,
                api_key=api_key,
                api_base=api_base,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
                headers=headers or {},
                provider_config=config,
            )

        return self._sync_audio_transcriptions(
            model=model,
            audio_file=audio_file,
            optional_params=optional_params,
            litellm_params=litellm_params,
            model_response=model_response,
            timeout=timeout,
            logging_obj=logging_obj,
            api_key=api_key,
            api_base=api_base,
            client=client if isinstance(client, HTTPHandler) else None,
            headers=headers or {},
            provider_config=config,
        )

    # ------------------------------------------------------------------
    # Helpers shared between sync and async paths
    # ------------------------------------------------------------------

    def _prepare(
        self,
        audio_file: FileTypes | None,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None,
        api_base: str | None,
        provider_config: SonioxAudioTranscriptionConfig,
        headers: dict[str, str],
    ) -> tuple[
        dict[str, str],  # auth headers
        str,  # api_base (no trailing slash)
        Mapping[str, object],  # body for POST /v1/transcriptions (without file_id/audio_url)
        _HandlerOptions,  # handler-only options (poll interval, cleanup, ...)
    ]:
        # Validate env -> auth headers.
        auth_headers: Final = provider_config.validate_environment(
            headers=headers,
            model="",  # unused
            messages=[],
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
        )

        base_url: Final = get_soniox_api_base(api_base)

        decoded: Final = decode_soniox_form_params(
            optional_params, drop_params=litellm_params.get("drop_params") is True or litellm.drop_params is True
        )
        if isinstance(decoded, SonioxInvalidFormParam):
            raise_soniox_form_error(decoded)

        # Server-side clamps. Caller-supplied poll settings (from request kwargs)
        # are bounded so an authenticated caller cannot force a worker into a
        # tight poll loop (zero interval) or pin it indefinitely (huge attempt
        # count). Total polling time is bounded by
        #   SONIOX_MAX_POLL_ATTEMPTS * SONIOX_MAX_POLL_INTERVAL.
        poll_interval: Final = _float_or_default(decoded.get("soniox_polling_interval"), SONIOX_DEFAULT_POLL_INTERVAL)
        max_attempts: Final = _int_or_default(
            decoded.get("soniox_max_polling_attempts"), SONIOX_DEFAULT_MAX_POLL_ATTEMPTS
        )
        cleanup: Final = _cleanup_targets(decoded.get("soniox_cleanup", SONIOX_DEFAULT_CLEANUP))
        language_hints: Final = soniox_language_hints(decoded.get("language"), decoded.get("language_hints"))

        # response_format is handled by LiteLLM post-processing, not Soniox.
        handler_opts: Final[_HandlerOptions] = {
            "poll_interval": max(SONIOX_MIN_POLL_INTERVAL, min(poll_interval, SONIOX_MAX_POLL_INTERVAL)),
            "max_attempts": max(1, min(max_attempts, SONIOX_MAX_POLL_ATTEMPTS)),
            "cleanup": cleanup,
            "filename_override": _optional_str(decoded.get("filename")),
            "audio_url": _optional_str(decoded.get("audio_url")),
            "file_id": _optional_str(decoded.get("file_id")),
            "response_format": _optional_str(decoded.get("response_format")),
        }

        provider_params: Final = MappingProxyType(
            {
                **{key: value for key, value in decoded.items() if key not in _NOT_FORWARDED_TO_SONIOX},
                **({} if language_hints is None else {"language_hints": language_hints}),
            }
        )
        return auth_headers, base_url, provider_params, handler_opts

    def _build_create_body(
        self,
        model: str,
        optional_params: Mapping[str, object],
        handler_opts: _HandlerOptions,
        file_id: str | None,
    ) -> dict[str, object]:
        body: Final[dict[str, object]] = {"model": model}
        # Soniox-native passthrough fields
        for key, value in optional_params.items():
            if value is None:
                continue
            body[key] = value

        if handler_opts.get("audio_url"):
            body["audio_url"] = handler_opts["audio_url"]
        if file_id:
            body["file_id"] = file_id

        return body

    @staticmethod
    def _redact_body_for_logging(body: dict[str, object]) -> dict[str, object]:
        """Return a shallow copy of ``body`` with secret fields redacted.

        Soniox's create-transcription body can include
        ``webhook_auth_header_value`` (a shared secret used to authenticate
        webhook callbacks). Forwarding that value to logging callbacks would
        let anyone with read access to those sinks forge webhook requests, so
        we replace any value of a known secret-bearing field with the literal
        ``"[REDACTED]"`` before logging. Non-secret fields are passed through
        unchanged.
        """
        if not body:
            return body
        redacted: Final = dict(body)
        for field in SONIOX_SECRET_FIELDS:
            if field in redacted and redacted[field] is not None:
                redacted[field] = "[REDACTED]"
        return redacted

    @staticmethod
    def _safe_log_pre_call(
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str,
        body: dict[str, object],
    ) -> None:
        try:
            logging_obj.pre_call(
                input=None,
                api_key=api_key,
                additional_args={
                    "api_base": join_api_base(api_base, "v1/transcriptions"),
                    "atranscription": True,
                    "complete_input_dict": SonioxAudioTranscriptionHandler._redact_body_for_logging(body),
                },
            )
        except Exception:
            # Logging hooks are best-effort: a misbehaving callback or third-party
            # observability integration must never break a real Soniox call.
            pass

    @staticmethod
    def _safe_log_post_call(
        logging_obj: LiteLLMLoggingObj,
        audio_file: FileTypes | None,
        api_key: str | None,
        body: dict[str, object],
        original_response: Mapping[str, object],
    ) -> None:
        try:
            logging_obj.post_call(
                input=get_audio_file_name(audio_file) if audio_file else None,
                api_key=api_key,
                additional_args={"complete_input_dict": SonioxAudioTranscriptionHandler._redact_body_for_logging(body)},
                original_response=original_response,
            )
        except Exception:
            # Logging hooks are best-effort: a misbehaving callback or third-party
            # observability integration must never break a real Soniox call.
            pass

    @staticmethod
    def _transcription_meta(response: httpx.Response) -> _TranscriptionMeta:
        polled: Final[_SonioxJsonView] = {"transcription": response.json()}
        return polled["transcription"]

    @staticmethod
    def _raise_for_response(
        response: httpx.Response,
        provider_config: SonioxAudioTranscriptionConfig,
        action: str,
    ) -> None:
        if response.status_code >= 400:
            try:
                payload: Final[_SonioxJsonView] = {"error": response.json()}
                message = payload["error"].get("error_message") or payload["error"].get("error") or response.text
            except Exception:
                message = response.text
            raise provider_config.get_error_class(
                error_message=f"Soniox {action} failed (HTTP {response.status_code}): {message}",
                status_code=response.status_code,
                headers=response.headers,
            )

    # ------------------------------------------------------------------
    # Sync flow
    # ------------------------------------------------------------------

    def _sync_audio_transcriptions(
        self,
        model: str,
        audio_file: FileTypes | None,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        model_response: TranscriptionResponse,
        timeout: float,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str | None,
        client: HTTPHandler | None,
        headers: dict[str, str],
        provider_config: SonioxAudioTranscriptionConfig,
    ) -> TranscriptionResponse:
        auth_headers, base_url, opt_params, handler_opts = self._prepare(
            audio_file=audio_file,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
            provider_config=provider_config,
            headers=headers,
        )

        http_client: Final = (
            client
            if isinstance(client, HTTPHandler)
            else (
                get_httpx_client(
                    params={"ssl_verify": litellm_params.get("ssl_verify", None)},
                )
            )
        )

        file_id = handler_opts.get("file_id")
        uploaded_file_id: str | None = None
        transcription_id: str | None = None

        try:
            if not file_id and not handler_opts.get("audio_url"):
                if audio_file is None:
                    raise SonioxException(
                        message=(
                            "Soniox transcription requires one of: a file argument, "
                            "an `audio_url` kwarg, or a `file_id` kwarg."
                        ),
                        status_code=400,
                        headers=None,
                    )
                uploaded_file_id = self._sync_upload_file(
                    http_client=http_client,
                    base_url=base_url,
                    auth_headers=auth_headers,
                    audio_file=audio_file,
                    filename_override=handler_opts.get("filename_override"),
                    timeout=timeout,
                    provider_config=provider_config,
                )
                file_id = uploaded_file_id

            body: Final = self._build_create_body(model, opt_params, handler_opts, file_id)
            self._safe_log_pre_call(logging_obj, api_key, base_url, body)

            create_resp: Final = http_client.post(
                url=join_api_base(base_url, "v1/transcriptions"),
                headers=auth_headers,
                json=body,
                timeout=timeout,
            )
            self._raise_for_response(create_resp, provider_config, "create transcription")
            created: Final[_SonioxJsonView] = {"resource": create_resp.json()}
            transcription_id = created["resource"]["id"]

            transcription_meta: Final = self._sync_poll_until_completed(
                http_client=http_client,
                base_url=base_url,
                auth_headers=auth_headers,
                transcription_id=transcription_id,
                poll_interval=handler_opts["poll_interval"],
                max_attempts=handler_opts["max_attempts"],
                timeout=timeout,
                provider_config=provider_config,
            )

            transcript_resp: Final = http_client.get(
                url=join_api_base(base_url, f"v1/transcriptions/{transcription_id}/transcript"),
                headers=auth_headers,
                timeout=timeout,
            )
            self._raise_for_response(transcript_resp, provider_config, "fetch transcript")
            fetched: Final[_SonioxJsonView] = {"transcript": transcript_resp.json()}

            payload: Final = {"transcription": transcription_meta, "transcript": fetched["transcript"]}
            response: Final = provider_config.build_response_from_payload(
                payload,
                model_response=model_response,
                response_format=handler_opts.get("response_format"),
            )

            self._safe_log_post_call(logging_obj, audio_file, api_key, body, payload)

            audio_duration_ms: Final = transcription_meta.get("audio_duration_ms")
            response.hidden_params.update(
                {
                    "model": model,
                    "custom_llm_provider": "soniox",
                    "audio_transcription_duration": (
                        float(audio_duration_ms) / 1000.0 if audio_duration_ms is not None else None
                    ),
                }
            )
            return response
        finally:
            self._sync_cleanup(
                http_client=http_client,
                base_url=base_url,
                auth_headers=auth_headers,
                cleanup=handler_opts["cleanup"],
                file_id_to_cleanup=uploaded_file_id,
                transcription_id=transcription_id,
                timeout=timeout,
            )

    def _sync_upload_file(
        self,
        http_client: HTTPHandler,
        base_url: str,
        auth_headers: dict[str, str],
        audio_file: FileTypes,
        filename_override: str | None,
        timeout: float,
        provider_config: SonioxAudioTranscriptionConfig,
    ) -> str:
        processed: Final = process_audio_file(audio_file)
        filename: Final = filename_override or processed.filename
        files: Final = {
            "file": (filename, processed.file_content, processed.content_type),
        }
        # `Authorization` header is fine; httpx sets multipart Content-Type.
        upload_headers: Final = {"Authorization": auth_headers["Authorization"]}
        resp: Final = http_client.post(
            url=join_api_base(base_url, "v1/files"),
            headers=upload_headers,
            files=files,
            timeout=timeout,
        )
        self._raise_for_response(resp, provider_config, "upload file")
        uploaded: Final[_SonioxJsonView] = {"resource": resp.json()}
        return uploaded["resource"]["id"]

    def _sync_poll_until_completed(
        self,
        http_client: HTTPHandler,
        base_url: str,
        auth_headers: dict[str, str],
        transcription_id: str,
        poll_interval: float,
        max_attempts: int,
        timeout: float,
        provider_config: SonioxAudioTranscriptionConfig,
    ) -> _TranscriptionMeta:
        for _ in range(max_attempts):
            resp = http_client.get(
                url=join_api_base(base_url, f"v1/transcriptions/{transcription_id}"),
                headers=auth_headers,
                timeout=timeout,
            )
            self._raise_for_response(resp, provider_config, "poll transcription")
            data = self._transcription_meta(resp)
            status = data.get("status")
            if status == "completed":
                return data
            if status == "error":
                raise provider_config.get_error_class(
                    error_message=(
                        f"Soniox transcription {transcription_id} failed: "
                        f"{data.get('error_message') or data.get('error_type') or 'unknown error'}"
                    ),
                    status_code=500,
                    headers=resp.headers,
                )
            time.sleep(poll_interval)
        raise provider_config.get_error_class(
            error_message=(
                f"Soniox transcription {transcription_id} did not complete after "
                f"{max_attempts} polling attempts (interval={poll_interval}s)."
            ),
            status_code=504,
            headers={},
        )

    def _sync_cleanup(
        self,
        http_client: HTTPHandler,
        base_url: str,
        auth_headers: dict[str, str],
        cleanup: Sequence[str],
        file_id_to_cleanup: str | None,
        transcription_id: str | None,
        timeout: float,
    ) -> None:
        if not cleanup:
            return
        if "transcription" in cleanup and transcription_id:
            try:
                http_client.delete(
                    url=join_api_base(base_url, f"v1/transcriptions/{transcription_id}"),
                    headers=auth_headers,
                    timeout=timeout,
                )
            except Exception:
                # Cleanup is best-effort: a failed delete leaves stale data on
                # Soniox but must not mask the original transcription result
                # (or, on the error path, the original error).
                pass
        if "file" in cleanup and file_id_to_cleanup:
            try:
                http_client.delete(
                    url=join_api_base(base_url, f"v1/files/{file_id_to_cleanup}"),
                    headers=auth_headers,
                    timeout=timeout,
                )
            except Exception:
                # Cleanup is best-effort; see comment above.
                pass

    # ------------------------------------------------------------------
    # Async flow
    # ------------------------------------------------------------------

    async def _async_audio_transcriptions(
        self,
        model: str,
        audio_file: FileTypes | None,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        model_response: TranscriptionResponse,
        timeout: float,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str | None,
        client: AsyncHTTPHandler | None,
        headers: dict[str, str],
        provider_config: SonioxAudioTranscriptionConfig,
    ) -> TranscriptionResponse:
        import litellm

        auth_headers, base_url, opt_params, handler_opts = self._prepare(
            audio_file=audio_file,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
            provider_config=provider_config,
            headers=headers,
        )

        http_client: Final = (
            client
            if isinstance(client, AsyncHTTPHandler)
            else (
                get_async_httpx_client(
                    llm_provider=litellm.LlmProviders.SONIOX,
                    params={"ssl_verify": litellm_params.get("ssl_verify", None)},
                )
            )
        )

        file_id = handler_opts.get("file_id")
        uploaded_file_id: str | None = None
        transcription_id: str | None = None

        try:
            if not file_id and not handler_opts.get("audio_url"):
                if audio_file is None:
                    raise SonioxException(
                        message=(
                            "Soniox transcription requires one of: a file argument, "
                            "an `audio_url` kwarg, or a `file_id` kwarg."
                        ),
                        status_code=400,
                        headers=None,
                    )
                uploaded_file_id = await self._async_upload_file(
                    http_client=http_client,
                    base_url=base_url,
                    auth_headers=auth_headers,
                    audio_file=audio_file,
                    filename_override=handler_opts.get("filename_override"),
                    timeout=timeout,
                    provider_config=provider_config,
                )
                file_id = uploaded_file_id

            body: Final = self._build_create_body(model, opt_params, handler_opts, file_id)
            self._safe_log_pre_call(logging_obj, api_key, base_url, body)

            create_resp: Final = await http_client.post(
                url=join_api_base(base_url, "v1/transcriptions"),
                headers=auth_headers,
                json=body,
                timeout=timeout,
            )
            self._raise_for_response(create_resp, provider_config, "create transcription")
            created: Final[_SonioxJsonView] = {"resource": create_resp.json()}
            transcription_id = created["resource"]["id"]

            transcription_meta: Final = await self._async_poll_until_completed(
                http_client=http_client,
                base_url=base_url,
                auth_headers=auth_headers,
                transcription_id=transcription_id,
                poll_interval=handler_opts["poll_interval"],
                max_attempts=handler_opts["max_attempts"],
                timeout=timeout,
                provider_config=provider_config,
            )

            transcript_resp: Final = await http_client.get(
                url=join_api_base(base_url, f"v1/transcriptions/{transcription_id}/transcript"),
                headers=auth_headers,
                timeout=timeout,
            )
            self._raise_for_response(transcript_resp, provider_config, "fetch transcript")
            fetched: Final[_SonioxJsonView] = {"transcript": transcript_resp.json()}

            payload: Final = {"transcription": transcription_meta, "transcript": fetched["transcript"]}
            response: Final = provider_config.build_response_from_payload(
                payload,
                model_response=model_response,
                response_format=handler_opts.get("response_format"),
            )

            self._safe_log_post_call(logging_obj, audio_file, api_key, body, payload)

            audio_duration_ms: Final = transcription_meta.get("audio_duration_ms")
            response.hidden_params.update(
                {
                    "model": model,
                    "custom_llm_provider": "soniox",
                    "audio_transcription_duration": (
                        float(audio_duration_ms) / 1000.0 if audio_duration_ms is not None else None
                    ),
                }
            )
            return response
        finally:
            await self._async_cleanup(
                http_client=http_client,
                base_url=base_url,
                auth_headers=auth_headers,
                cleanup=handler_opts["cleanup"],
                file_id_to_cleanup=uploaded_file_id,
                transcription_id=transcription_id,
                timeout=timeout,
            )

    async def _async_upload_file(
        self,
        http_client: AsyncHTTPHandler,
        base_url: str,
        auth_headers: dict[str, str],
        audio_file: FileTypes,
        filename_override: str | None,
        timeout: float,
        provider_config: SonioxAudioTranscriptionConfig,
    ) -> str:
        processed: Final = process_audio_file(audio_file)
        filename: Final = filename_override or processed.filename
        files: Final = {
            "file": (filename, processed.file_content, processed.content_type),
        }
        upload_headers: Final = {"Authorization": auth_headers["Authorization"]}
        resp: Final = await http_client.post(
            url=join_api_base(base_url, "v1/files"),
            headers=upload_headers,
            files=files,
            timeout=timeout,
        )
        self._raise_for_response(resp, provider_config, "upload file")
        uploaded: Final[_SonioxJsonView] = {"resource": resp.json()}
        return uploaded["resource"]["id"]

    async def _async_poll_until_completed(
        self,
        http_client: AsyncHTTPHandler,
        base_url: str,
        auth_headers: dict[str, str],
        transcription_id: str,
        poll_interval: float,
        max_attempts: int,
        timeout: float,
        provider_config: SonioxAudioTranscriptionConfig,
    ) -> _TranscriptionMeta:
        for _ in range(max_attempts):
            resp = await http_client.get(
                url=join_api_base(base_url, f"v1/transcriptions/{transcription_id}"),
                headers=auth_headers,
                timeout=timeout,
            )
            self._raise_for_response(resp, provider_config, "poll transcription")
            data = self._transcription_meta(resp)
            status = data.get("status")
            if status == "completed":
                return data
            if status == "error":
                raise provider_config.get_error_class(
                    error_message=(
                        f"Soniox transcription {transcription_id} failed: "
                        f"{data.get('error_message') or data.get('error_type') or 'unknown error'}"
                    ),
                    status_code=500,
                    headers=resp.headers,
                )
            await asyncio.sleep(poll_interval)
        raise provider_config.get_error_class(
            error_message=(
                f"Soniox transcription {transcription_id} did not complete after "
                f"{max_attempts} polling attempts (interval={poll_interval}s)."
            ),
            status_code=504,
            headers={},
        )

    async def _async_cleanup(
        self,
        http_client: AsyncHTTPHandler,
        base_url: str,
        auth_headers: dict[str, str],
        cleanup: Sequence[str],
        file_id_to_cleanup: str | None,
        transcription_id: str | None,
        timeout: float,
    ) -> None:
        if not cleanup:
            return
        if "transcription" in cleanup and transcription_id:
            try:
                await http_client.delete(
                    url=join_api_base(base_url, f"v1/transcriptions/{transcription_id}"),
                    headers=auth_headers,
                    timeout=timeout,
                )
            except Exception:
                # Cleanup is best-effort: a failed delete leaves stale data on
                # Soniox but must not mask the original transcription result
                # (or, on the error path, the original error).
                pass
        if "file" in cleanup and file_id_to_cleanup:
            try:
                await http_client.delete(
                    url=join_api_base(base_url, f"v1/files/{file_id_to_cleanup}"),
                    headers=auth_headers,
                    timeout=timeout,
                )
            except Exception:
                # Cleanup is best-effort; see comment above.
                pass
