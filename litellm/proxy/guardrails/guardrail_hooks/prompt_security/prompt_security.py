import asyncio
import base64
import os
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Optional

import httpx
from fastapi import HTTPException
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.exceptions import Timeout as LiteLLMTimeout
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import decoded_json_object, iter_items, joined, length_of, require_get
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    DataUri,
    parse_data_uri_header,
    parse_data_uri_leniently,
)
from litellm.llms.base_llm.guardrail_translation.utils import (
    message_slot_texts,
    message_with_slot_texts,
    message_with_speech_styles_as_texts,
)
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.guardrails.guardrail_hooks.prompt_security import PromptSecurityGuardrailConfigModel


_SANITIZE_FILE_FAIL_OPEN_TIMEOUT_SECONDS: Final = 30.0
_SANITIZE_FILE_QUEUED_STATUSES: Final = frozenset({"created", "in progress"})
_PROTECT_ROLES: Final = frozenset({"system", "user", "assistant"})
_DECODED_JSON: Final = TypeAdapter(object)


class PromptSecurityGuardrailMissingSecrets(Exception):
    pass


def _modified_or_original(text: str, verdict: "_ProtectVerdict") -> str:
    modified_text: Final = verdict.get("modified_text") if verdict.get("action") == "modify" else None
    return text if modified_text is None else modified_text


def _inputs_with_structured_messages(
    inputs: GenericGuardrailAPIInputs, rewritten_messages: Sequence[AllMessageValues] | None
) -> GenericGuardrailAPIInputs:
    if rewritten_messages is None:
        return inputs
    patched: Final[GenericGuardrailAPIInputs] = {
        **inputs,
        "structured_messages": list(rewritten_messages),
    }
    return patched


def _inputs_with_modifications(
    inputs: GenericGuardrailAPIInputs,
    modified_texts: list[str],
    rewritten_messages: Sequence[AllMessageValues] | None,
) -> GenericGuardrailAPIInputs:
    if not modified_texts:
        return _inputs_with_structured_messages(inputs, rewritten_messages)
    with_texts: Final[GenericGuardrailAPIInputs] = {**inputs, "texts": modified_texts}
    return _inputs_with_structured_messages(with_texts, rewritten_messages)


class _ProtectVerdict(TypedDict, total=False):
    """One side (``prompt`` or ``response``) of an ``/api/protect`` verdict."""

    action: ReadOnly[str]
    violations: ReadOnly[Sequence[str]]
    modified_messages: ReadOnly[Sequence[Mapping[str, object]]]
    modified_text: ReadOnly[str]


class _ProtectResult(TypedDict, total=False):
    prompt: ReadOnly[_ProtectVerdict | None]
    response: ReadOnly[_ProtectVerdict | None]


class _ProtectResponse(TypedDict, total=False):
    result: ReadOnly[_ProtectResult]


class _SanitizeMetadata(TypedDict, total=False):
    action: ReadOnly[str]
    violations: ReadOnly[Sequence[str]]


class _SanitizeStatusResponse(TypedDict, total=False):
    """One poll of ``/api/sanitizeFile``."""

    status: ReadOnly[str]
    content: ReadOnly[str]
    metadata: ReadOnly[_SanitizeMetadata]


class _SanitizeResult(TypedDict):
    action: ReadOnly[str]
    content: ReadOnly[str | None]
    metadata: ReadOnly[_SanitizeMetadata]
    violations: ReadOnly[Sequence[str]]


def _sanitized_data_uri(url: str, scanned: DataUri, payload: str) -> str:
    """A data URI holding only `payload`: the strict spelling keeps its parameters, any other keeps just its type."""
    header: Final = parse_data_uri_header(url)
    media_type: Final = (
        ";".join((header.media_type, *header.parameters))
        if header is not None and header.is_base64
        else scanned.media_type
    )
    return f"data:{media_type};base64,{payload}"


class PromptSecurityGuardrail(CustomGuardrail):
    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
        ]

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        user: str | None = None,
        system_prompt: str | None = None,
        check_tool_results: bool | None = None,
        streaming_transform_mode: Literal["block_only", "incremental_diff"] | None = None,
        file_sanitization_timeout: float = _SANITIZE_FILE_FAIL_OPEN_TIMEOUT_SECONDS,
        file_sanitization_fail_open: bool | None = None,
        block_on_file_modify: bool | None = None,
        **kwargs,
    ):
        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))
        self.async_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)
        self.api_key = api_key or os.environ.get("PROMPT_SECURITY_API_KEY")
        self.api_base = api_base or os.environ.get("PROMPT_SECURITY_API_BASE")
        self.user = user or os.environ.get("PROMPT_SECURITY_USER")
        self.system_prompt = system_prompt or os.environ.get("PROMPT_SECURITY_SYSTEM_PROMPT")

        # Configure whether to check tool/function results for indirect prompt injection
        # Default: False (Filter out tool/function messages)
        # True: Transform to "other" role and send to API
        if check_tool_results is None:
            check_tool_results_env: Final = os.environ.get("PROMPT_SECURITY_CHECK_TOOL_RESULTS", "false").lower()
            self.check_tool_results = check_tool_results_env in ("true", "1", "yes")
        else:
            self.check_tool_results = check_tool_results

        if not self.api_key or not self.api_base:
            msg: Final = (
                "Couldn't get Prompt Security api base or key, "
                "either set the `PROMPT_SECURITY_API_BASE` and `PROMPT_SECURITY_API_KEY` in the environment "
                "or pass them as parameters to the guardrail in the config file"
            )
            raise PromptSecurityGuardrailMissingSecrets(msg)

        self.streaming_transform_mode: Literal["block_only", "incremental_diff"] = (
            "block_only" if streaming_transform_mode is None else streaming_transform_mode
        )

        # Configuration for file sanitization
        self.max_poll_attempts = 30  # Maximum number of polling attempts
        self.poll_interval = 2  # Seconds between polling attempts
        self.file_sanitization_timeout = file_sanitization_timeout
        self.file_sanitization_fail_open = file_sanitization_fail_open is not False
        self.block_on_file_modify = block_on_file_modify is not False

        super().__init__(**kwargs)

    def supports_scan_only_tool_results(self) -> bool:
        return self.check_tool_results

    def supports_structured_messages(self) -> bool:
        return False

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        """
        Apply Prompt Security guardrail to the given inputs.

        This method is called by LiteLLM's guardrail framework for ALL endpoints:
        - /chat/completions
        - /responses
        - /messages (Anthropic)
        - /embeddings
        - /image/generations
        - /audio/transcriptions
        - /rerank
        - MCP server
        - and more...

        Args:
            inputs: Dictionary containing:
                - texts: List of texts to check
                - images: Optional list of image URLs
                - tool_calls: Optional list of tool calls
                - structured_messages: Optional full message structure
            request_data: The original request data
            input_type: "request" for input checking, "response" for output checking
            logging_obj: Optional logging object

        Returns:
            The inputs (potentially modified if action is "modify")

        Raises:
            HTTPException: If content is blocked by Prompt Security
        """
        texts: Final = inputs.get("texts", [])
        images: Final = inputs.get("images", [])
        structured_messages: Final = inputs.get("structured_messages", [])

        # Resolve user API key alias from request metadata
        user_api_key_alias: Final = self._resolve_key_alias_from_request_data(request_data)

        verbose_proxy_logger.debug(
            "Prompt Security Guardrail: apply_guardrail called with input_type=%s, "
            "texts=%d, images=%d, structured_messages=%d",
            input_type,
            len(texts),
            len(images),
            len(structured_messages),
        )

        if input_type == "request":
            return await self._apply_guardrail_on_request(
                inputs=inputs,
                texts=texts,
                images=images,
                structured_messages=structured_messages,
                request_data=request_data,
                user_api_key_alias=user_api_key_alias,
            )
        else:  # response
            return await self._apply_guardrail_on_response(
                inputs=inputs,
                texts=texts,
                user_api_key_alias=user_api_key_alias,
            )

    async def _apply_guardrail_on_request(
        self,
        inputs: GenericGuardrailAPIInputs,
        texts: list[str],
        images: list[str],
        structured_messages: Sequence[AllMessageValues],
        request_data: object,
        user_api_key_alias: str | None,
    ) -> GenericGuardrailAPIInputs:
        """Handle request-side guardrail checks."""
        # If we have structured messages, use them (they contain role information)
        # Otherwise, convert texts to simple user messages
        if structured_messages:
            messages = [message_with_speech_styles_as_texts(message) for message in structured_messages]
        else:
            messages = [{"role": "user", "content": text} for text in texts]

        # Process any embedded files/images in messages
        messages = await self.process_message_files(messages, user_api_key_alias=user_api_key_alias)

        # Also process standalone images from inputs
        if images:
            await self._process_standalone_images(images, user_api_key_alias)

        # Filter messages by role for the API call
        filtered_messages: Final = self.filter_messages_by_role(messages)

        if not filtered_messages:
            verbose_proxy_logger.debug("Prompt Security Guardrail: No messages to check after filtering")
            return inputs

        # Call Prompt Security API
        headers: Final = self._build_headers(user_api_key_alias)
        payload: Final = {
            "messages": filtered_messages,
            "user": user_api_key_alias or self.user,
            "system_prompt": self.system_prompt,
        }

        self._log_api_request(
            method="POST",
            url=f"{self.api_base}/api/protect",
            headers=headers,
            payload={"messages_count": len(filtered_messages)},
        )

        response: Final = await self.async_handler.post(
            f"{self.api_base}/api/protect",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        res: Final = require_get(_DECODED_JSON.validate_python(response.json()))

        self._log_api_response(
            url=f"{self.api_base}/api/protect",
            status_code=response.status_code,
            payload={"result": res.get("result")},
        )

        result: Final = require_get(res.get("result", {})).get("prompt", {})
        if result is None:
            return inputs

        verdict: Final = require_get(result)
        action: Final = verdict.get("action")
        violations: Final = verdict.get("violations", [])

        if action == "block":
            raise HTTPException(
                status_code=400,
                detail="Blocked by Prompt Security, Violations: " + joined(", ", violations),
            )
        elif action == "modify":
            modified_messages: Final = verdict.get("modified_messages", [])
            return _inputs_with_modifications(
                inputs,
                self._extract_texts_from_messages(iter_items(modified_messages)),
                self._structured_messages_with_modifications(structured_messages, modified_messages),
            )

        return inputs

    def _is_sent_to_protect(self, message: Mapping[str, object]) -> bool:
        return self.check_tool_results or message.get("role") in _PROTECT_ROLES

    def _structured_messages_with_modifications(
        self,
        structured_messages: Sequence[AllMessageValues],
        modified_messages: object,
    ) -> tuple[AllMessageValues, ...] | None:
        sent_indices: Final = tuple(
            index for index, message in enumerate(structured_messages) if self._is_sent_to_protect(message)
        )
        if not sent_indices or len(sent_indices) != length_of(modified_messages):
            return None
        rewritten: Final = tuple(
            message_with_slot_texts(structured_messages[index], self._extract_texts_from_messages((modified,)))
            for index, modified in zip(sent_indices, iter_items(modified_messages))
        )
        replacements: Final = MappingProxyType(
            {index: message for index, message in zip(sent_indices, rewritten) if message is not None}
        )
        if len(replacements) != len(sent_indices):
            return None
        return tuple(replacements.get(index, message) for index, message in enumerate(structured_messages))

    async def _apply_guardrail_on_response(
        self,
        inputs: GenericGuardrailAPIInputs,
        texts: list[str],
        user_api_key_alias: str | None,
    ) -> GenericGuardrailAPIInputs:
        """Handle response-side guardrail checks, one protect verdict per text.

        Prompt Security rewrites a single string, so texts from several choices must be scanned separately
        or one ``modified_text`` cannot be mapped back onto the choice it came from. It also returns no span
        offsets, so on a stream every text is held back in full until the final verdict: a value the vendor
        redacts later may start anywhere in text that looked clean so far, and streamed bytes cannot be recalled.
        """
        if not texts:
            return inputs

        verdicts: Final = await asyncio.gather(
            *(self._protect_response_text(text, user_api_key_alias) for text in texts)
        )
        violations: Final = tuple(
            violation
            for verdict in verdicts
            if verdict.get("action") == "block"
            for violation in verdict.get("violations", ())
        )
        if any(verdict.get("action") == "block" for verdict in verdicts):
            raise HTTPException(
                status_code=400,
                detail="Blocked by Prompt Security, Violations: " + ", ".join(violations),
            )
        returned_texts: Final = [
            _modified_or_original(text, verdict) for text, verdict in zip(texts, verdicts, strict=True)
        ]
        patched: Final[GenericGuardrailAPIInputs] = {
            **inputs,
            "texts": returned_texts,
            "stream_holdback_chars": [len(text) for text in returned_texts],
        }
        return patched

    async def _protect_response_text(self, text: str, user_api_key_alias: str | None) -> _ProtectVerdict:
        headers: Final = self._build_headers(user_api_key_alias)
        payload: Final = {
            "response": text,
            "user": user_api_key_alias or self.user,
            "system_prompt": self.system_prompt,
        }

        self._log_api_request(
            method="POST",
            url=f"{self.api_base}/api/protect",
            headers=headers,
            payload={"response_length": len(text)},
        )

        response: Final = await self.async_handler.post(
            f"{self.api_base}/api/protect",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        res: Final[_ProtectResponse] = response.json()

        self._log_api_response(
            url=f"{self.api_base}/api/protect",
            status_code=response.status_code,
            payload={"result": res.get("result")},
        )

        verdict: Final = res.get("result", {}).get("response", {})
        return {} if verdict is None else verdict

    def _extract_texts_from_messages(self, messages: Iterable[object]) -> list[str]:
        return [text for message in messages for text in message_slot_texts(decoded_json_object(message))]

    async def _process_standalone_images(self, images: list[str], user_api_key_alias: str | None) -> None:
        """Process standalone images from inputs (data URLs)."""
        for image_url in images:
            if (data_uri := parse_data_uri_leniently(image_url)) is not None:
                try:
                    file_data = base64.b64decode(data_uri.data)
                    extension = data_uri.media_type.split("/")[-1]
                    filename = f"image.{extension}"

                    result = await self.sanitize_file_content(
                        file_data, filename, user_api_key_alias=user_api_key_alias
                    )
                    self._raise_if_file_blocked(result, "Image")
                except HTTPException:
                    raise
                except Exception as e:
                    verbose_proxy_logger.error("Error processing image: %s", e)

    @staticmethod
    def _resolve_key_alias_from_request_data(request_data: dict) -> str | None:
        """Resolve user API key alias from request_data metadata."""
        # Check litellm_metadata first (set by guardrail framework)
        litellm_metadata: Final = request_data.get("litellm_metadata", {})
        if litellm_metadata:
            alias = litellm_metadata.get("user_api_key_alias")
            if alias:
                return alias

        # Then check regular metadata
        metadata: Final = request_data.get("metadata", {})
        if metadata:
            alias = metadata.get("user_api_key_alias")
            if alias:
                return alias

        return None

    async def sanitize_file_content(
        self,
        file_data: bytes,
        filename: str,
        user_api_key_alias: str | None = None,
    ) -> _SanitizeResult:
        """
        Sanitize file content using Prompt Security API.
        Returns: dict with keys 'action', 'content', 'metadata'
        """
        try:
            return await asyncio.wait_for(
                self._sanitize_file_content(file_data, filename, user_api_key_alias),
                timeout=self.file_sanitization_timeout,
            )
        except (asyncio.TimeoutError, httpx.TimeoutException, LiteLLMTimeout) as exc:
            if not self.file_sanitization_fail_open:
                verbose_proxy_logger.error(
                    "Prompt Security Guardrail: file sanitization for %s timed out with %s; failing closed",
                    filename,
                    type(exc).__name__,
                )
                raise HTTPException(status_code=408, detail="File sanitization timeout") from exc

            verbose_proxy_logger.error(
                "Prompt Security Guardrail: file sanitization for %s timed out with %s; failing open",
                filename,
                type(exc).__name__,
            )
            fail_open_result: Final[_SanitizeResult] = {
                "action": "allow",
                "content": None,
                "metadata": {},
                "violations": (),
            }
            return fail_open_result

    async def _sanitize_file_content(
        self,
        file_data: bytes,
        filename: str,
        user_api_key_alias: str | None,
    ) -> _SanitizeResult:
        headers: Final = {"APP-ID": self.api_key}
        if user_api_key_alias:
            headers["X-LiteLLM-Key-Alias"] = user_api_key_alias

        self._log_api_request(
            method="POST",
            url=f"{self.api_base}/api/sanitizeFile",
            headers=headers,
            payload=f"file upload: {filename}",
        )

        # Step 1: Upload file for sanitization
        files: Final = {"file": (filename, file_data)}
        upload_response: Final = await self.async_handler.post(
            f"{self.api_base}/api/sanitizeFile",
            headers=headers,
            files=files,
            timeout=self.timeout,
        )
        upload_response.raise_for_status()
        upload_result: Final = _DECODED_JSON.validate_python(upload_response.json())
        job_id: Final = require_get(upload_result).get("jobId")

        self._log_api_response(
            url=f"{self.api_base}/api/sanitizeFile",
            status_code=upload_response.status_code,
            payload={"jobId": job_id},
        )

        if not job_id:
            raise HTTPException(status_code=500, detail="Failed to get jobId from Prompt Security")

        verbose_proxy_logger.debug("Prompt Security Guardrail: File sanitization started with jobId=%s", job_id)

        # Step 2: Poll for results
        for attempt in range(self.max_poll_attempts):
            await asyncio.sleep(self.poll_interval)

            self._log_api_request(
                method="GET",
                url=f"{self.api_base}/api/sanitizeFile",
                headers=headers,
                payload={"jobId": job_id},
            )
            poll_response = await self.async_handler.get(
                f"{self.api_base}/api/sanitizeFile",
                headers=headers,
                params={"jobId": job_id},
                timeout=self.timeout,
            )
            poll_response.raise_for_status()
            result: _SanitizeStatusResponse = poll_response.json()

            self._log_api_response(
                url=f"{self.api_base}/api/sanitizeFile",
                status_code=poll_response.status_code,
                payload={"jobId": job_id, "status": result.get("status")},
            )

            status = result.get("status")

            if status == "done":
                verbose_proxy_logger.debug(
                    "Prompt Security Guardrail: File sanitization completed for jobId=%s",
                    job_id,
                )
                return {
                    "action": result.get("metadata", {}).get("action", "allow"),
                    "content": result.get("content"),
                    "metadata": result.get("metadata", {}),
                    "violations": result.get("metadata", {}).get("violations", []),
                }

            if status not in _SANITIZE_FILE_QUEUED_STATUSES:
                raise HTTPException(status_code=500, detail=f"Unexpected sanitization status: {status}")

            verbose_proxy_logger.debug(
                "Prompt Security Guardrail: File sanitization status=%s for jobId=%s (attempt %d/%d)",
                status,
                job_id,
                attempt + 1,
                self.max_poll_attempts,
            )

        raise HTTPException(status_code=408, detail="File sanitization timeout")

    def _raise_if_file_blocked(self, sanitization_result: _SanitizeResult, resource_name: str) -> None:
        action: Final = sanitization_result.get("action")
        if action != "block" and not (action == "modify" and self.block_on_file_modify):
            return

        violations: Final = sanitization_result.get("violations", ())
        raise HTTPException(
            status_code=400,
            detail=f"{resource_name} blocked by Prompt Security. Violations: {', '.join(violations)}",
        )

    async def _process_image_url_item(self, item: dict, user_api_key_alias: str | None) -> dict[str, object]:
        """Process and sanitize image_url items."""
        image_url_data: Final = item.get("image_url", {})
        url: Final = image_url_data.get("url", "") if isinstance(image_url_data, dict) else image_url_data

        data_uri: Final = parse_data_uri_leniently(url)
        if data_uri is None or not isinstance(url, str):
            return item

        try:
            file_data: Final = base64.b64decode(data_uri.data)
            extension: Final = data_uri.media_type.split("/")[-1]
            filename: Final = f"image.{extension}"

            sanitization_result: Final = await self.sanitize_file_content(
                file_data, filename, user_api_key_alias=user_api_key_alias
            )
            action: Final = sanitization_result.get("action")
            self._raise_if_file_blocked(sanitization_result, "File")

            if action == "modify":
                sanitized_content: Final = sanitization_result.get("content", "")
                if sanitized_content:
                    sanitized_encoded: Final = base64.b64encode(sanitized_content.encode()).decode()
                    sanitized_url: Final = _sanitized_data_uri(url, data_uri, sanitized_encoded)
                    if isinstance(image_url_data, dict):
                        image_url_data["url"] = sanitized_url
                    else:
                        item["image_url"] = sanitized_url
                    verbose_proxy_logger.info("File content modified by Prompt Security")

            return item
        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.error("Error sanitizing image file: %s", e)
            raise HTTPException(status_code=500, detail=f"File sanitization failed: {e}")

    async def _process_document_item(self, item: dict, user_api_key_alias: str | None) -> dict[str, object]:
        """Process and sanitize document/file items."""
        doc_data: Final = item.get("document") or item.get("file") or item
        url_key: Final = "file_data" if isinstance(doc_data, dict) and not doc_data.get("url") else "url"

        if isinstance(doc_data, dict):
            url = doc_data.get(url_key) or ""
            doc_content = doc_data.get("data", "")
        else:
            url = doc_data if isinstance(doc_data, str) else ""
            doc_content = ""

        data_uri: Final = parse_data_uri_leniently(url)
        if data_uri is None and not doc_content:
            return item

        try:
            if data_uri is not None:
                file_data = base64.b64decode(data_uri.data)
                mime_type = data_uri.media_type
            else:
                file_data = base64.b64decode(doc_content)
                mime_type = (
                    doc_data.get("mime_type", "application/pdf") if isinstance(doc_data, dict) else "application/pdf"
                )

            if "pdf" in mime_type:
                filename = "document.pdf"
            elif "word" in mime_type or "docx" in mime_type:
                filename = "document.docx"
            elif "excel" in mime_type or "xlsx" in mime_type:
                filename = "document.xlsx"
            else:
                extension: Final = mime_type.split("/")[-1]
                filename = f"document.{extension}"

            verbose_proxy_logger.info("Sanitizing document: %s", filename)

            sanitization_result: Final = await self.sanitize_file_content(
                file_data, filename, user_api_key_alias=user_api_key_alias
            )
            action: Final = sanitization_result.get("action")
            self._raise_if_file_blocked(sanitization_result, "Document")

            if action == "modify":
                sanitized_content: Final = sanitization_result.get("content", "")
                if sanitized_content:
                    sanitized_encoded: Final = base64.b64encode(
                        sanitized_content if isinstance(sanitized_content, bytes) else sanitized_content.encode()
                    ).decode()

                    if data_uri is not None and isinstance(url, str):
                        sanitized_url: Final = _sanitized_data_uri(url, data_uri, sanitized_encoded)
                        if isinstance(doc_data, dict):
                            doc_data[url_key] = sanitized_url
                    elif isinstance(doc_data, dict):
                        doc_data["data"] = sanitized_encoded

                    verbose_proxy_logger.info("Document content modified by Prompt Security")

            return item
        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.error("Error sanitizing document: %s", e)
            raise HTTPException(status_code=500, detail=f"Document sanitization failed: {e}")

    async def process_message_files(self, messages: list, user_api_key_alias: str | None = None) -> list:
        """Process messages and sanitize any file content (images, documents, PDFs, etc.)."""
        processed_messages: Final = []

        for message in messages:
            content = message.get("content")

            if not isinstance(content, list):
                processed_messages.append(message)
                continue

            processed_content = []
            for item in content:
                if isinstance(item, dict):
                    item_type = item.get("type")
                    if item_type == "image_url":
                        item = await self._process_image_url_item(item, user_api_key_alias)
                    elif item_type in ["document", "file"]:
                        item = await self._process_document_item(item, user_api_key_alias)

                processed_content.append(item)

            processed_message = message.copy()
            processed_message["content"] = processed_content
            processed_messages.append(processed_message)

        return processed_messages

    def filter_messages_by_role(self, messages: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
        """Filter messages to only include standard OpenAI/Anthropic roles.

        Behavior depends on check_tool_results flag:
        - False (default): Filters out tool/function roles completely
        - True: Transforms tool/function to "other" role and includes them

        This allows checking tool results for indirect prompt injection when enabled.
        """
        filtered_messages: Final[list[Mapping[str, object]]] = []
        transformed_count = 0
        filtered_count = 0

        for message in messages:
            role = message.get("role", "")
            if role in _PROTECT_ROLES:
                filtered_messages.append(message)
            else:
                if self.check_tool_results:
                    transformed_message = {
                        "role": "other",
                        **{key: value for key, value in message.items() if key != "role"},
                    }
                    filtered_messages.append(transformed_message)
                    transformed_count += 1
                    verbose_proxy_logger.debug(
                        "Prompt Security Guardrail: Transformed message from role '%s' to 'other'",
                        role,
                    )
                else:
                    filtered_count += 1
                    verbose_proxy_logger.debug(
                        "Prompt Security Guardrail: Filtered message with role '%s'",
                        role,
                    )

        if transformed_count > 0:
            verbose_proxy_logger.debug(
                "Prompt Security Guardrail: Transformed %d tool/function messages to 'other' role",
                transformed_count,
            )

        if filtered_count > 0:
            verbose_proxy_logger.debug(
                "Prompt Security Guardrail: Filtered %d messages (%d -> %d messages)",
                filtered_count,
                len(messages),
                len(filtered_messages),
            )

        return filtered_messages

    def _build_headers(self, user_api_key_alias: str | None = None) -> dict[str, str | None]:
        headers: Final = {"APP-ID": self.api_key, "Content-Type": "application/json"}
        if user_api_key_alias:
            headers["X-LiteLLM-Key-Alias"] = user_api_key_alias
        return headers

    @staticmethod
    def _redact_headers(headers: Mapping[str, str | None]) -> dict[str, str | None]:
        return {name: ("REDACTED" if name.lower() == "app-id" else value) for name, value in headers.items()}

    def _log_api_request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str | None],
        payload: object,
    ) -> None:
        verbose_proxy_logger.debug(
            "Prompt Security request %s %s headers=%s payload=%s",
            method,
            url,
            self._redact_headers(headers),
            payload,
        )

    def _log_api_response(
        self,
        url: str,
        status_code: int,
        payload: object,
    ) -> None:
        verbose_proxy_logger.debug(
            "Prompt Security response %s status=%s payload=%s",
            url,
            status_code,
            payload,
        )

    @staticmethod
    def get_config_model() -> type["PromptSecurityGuardrailConfigModel"] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.prompt_security import (
            PromptSecurityGuardrailConfigModel,
        )

        return PromptSecurityGuardrailConfigModel
