from __future__ import annotations

import asyncio
import base64
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Final, Literal, Protocol
from urllib.parse import urlparse
from uuid import uuid4

import httpx
import requests
from fastapi import HTTPException
from httpx import HTTPStatusError
from requests.auth import HTTPBasicAuth
from typing_extensions import (
    ReadOnly,
    TypedDict,
    TypeIs,  # noqa: TID251  # TypeIs reaches typing only on 3.13
    Unpack,
)

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import ChatCompletionToolCallChunk
from litellm.types.proxy.guardrails.guardrail_hooks.hiddenlayer import (
    HiddenlayerAction,
    HiddenlayerMessages,
)
from litellm.types.utils import ChatCompletionMessageToolCall, GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from pydantic import BaseModel

    from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel


_AUTH_TIMEOUT_SECONDS: Final[float] = 30.0


class _CustomGuardrailOptions(TypedDict, total=False, extra_items=object):
    """Base-class constructor options carried by this guardrail's forwarded keyword arguments."""

    guardrail_name: ReadOnly[str | None]
    supported_event_hooks: list[GuardrailEventHooks] | None


class _HiddenlayerEvaluation(TypedDict, total=False):
    action: ReadOnly[str]
    threat_level: ReadOnly[str]


class _HiddenlayerAnalysisEntry(TypedDict, total=False):
    name: ReadOnly[str]
    detected: ReadOnly[bool]


class _HiddenlayerModifiedMessage(TypedDict):
    content: ReadOnly[str | list[Mapping[str, str]]]


class _HiddenlayerModifiedSide(TypedDict):
    messages: ReadOnly[list[_HiddenlayerModifiedMessage]]


class _HiddenlayerResponse(TypedDict, total=False):
    evaluation: ReadOnly[_HiddenlayerEvaluation]
    analysis: ReadOnly[Sequence[_HiddenlayerAnalysisEntry]]
    modified_data: ReadOnly[Mapping[str, _HiddenlayerModifiedSide]]


class _ProxyServerRequest(TypedDict, total=False):
    headers: ReadOnly[dict[str, str]]


class _HiddenlayerRequestData(TypedDict, total=False):
    proxy_server_request: ReadOnly[_ProxyServerRequest]


class _LoggedCallMetadata(TypedDict, total=False):
    headers: ReadOnly[dict[str, str]]


class _LoggedCallLitellmParams(TypedDict, total=False):
    metadata: ReadOnly[_LoggedCallMetadata]


class _HiddenlayerOutputMessage(TypedDict, total=False):
    content: ReadOnly[str | list[Mapping[str, str]]]


class _HiddenlayerChoiceMessage(TypedDict, total=False):
    content: ReadOnly[str]


class _HiddenlayerChoice(TypedDict, total=False):
    message: ReadOnly[_HiddenlayerChoiceMessage]


class _HiddenlayerV2Output(TypedDict, total=False):
    messages: ReadOnly[Sequence[_HiddenlayerOutputMessage]]
    choices: ReadOnly[Sequence[_HiddenlayerChoice]]


class _HiddenlayerV2OutputView(TypedDict):
    """Typed read of the untyped JSON body returned by the HiddenLayer detection endpoints."""

    evaluation: ReadOnly[_HiddenlayerV2Output]


_HiddenlayerV2Payload = Mapping[str, object] | list[ChatCompletionToolCallChunk] | list[ChatCompletionMessageToolCall]


class _LoggedCallDetails(Protocol):
    """Logging object view that exposes its untyped call details with the shape this guardrail reads."""

    @property
    def model_call_details(self) -> Mapping[str, _LoggedCallLitellmParams]: ...


class _TokenPayloadSource(Protocol):
    """Response view that decodes the HiddenLayer OAuth token body as a string mapping."""

    def json(self) -> Mapping[str, str]: ...


class _InteractionPayloadSource(Protocol):
    """Response view that decodes the HiddenLayer v1 interaction body with the shape this guardrail reads."""

    def json(self) -> _HiddenlayerResponse: ...


def _interaction_body(response: _InteractionPayloadSource) -> _HiddenlayerResponse:
    return response.json()


def _proxy_server_request(request_data: _HiddenlayerRequestData) -> _ProxyServerRequest | None:
    return request_data.get("proxy_server_request")


def _proxy_request_headers(request_data: _HiddenlayerRequestData) -> dict[str, str]:
    return request_data.get("proxy_server_request", {}).get("headers", {})


def _logged_request_headers(logging_obj: _LoggedCallDetails) -> dict[str, str]:
    return logging_obj.model_call_details.get("litellm_params", {}).get("metadata", {}).get("headers", {})


def _token_payload(response: _TokenPayloadSource) -> Mapping[str, str]:
    return response.json()


def _header_value(headers: Mapping[str, str], key: str, default: str) -> str:
    return headers.get(key, default)


def _is_mapping(
    value: object,
) -> TypeIs[Mapping[object, object]]:  # guard-ok: isinstance decides it, keys and values stay object
    return isinstance(value, Mapping)


def _scannable_part(item: object) -> object | None:
    if not _is_mapping(item):
        return item
    if item.get("type") == "image_url":
        return None

    file: Final = item.get("file")
    if item.get("type") != "file" or not _is_mapping(file):
        return item
    file_data: Final = file.get("file_data")
    rest: Final = {key: value for key, value in file.items() if key != "file_data"}
    if not isinstance(file_data, str):
        return item
    text: Final = _scannable_file_data(file_data)
    return {**item, "file": rest if text is None else {**rest, "file_data": text}}


def _scannable_file_data(file_data: str) -> str | None:
    """The text a file part's `file_data` gives the scanner, or None for encoded bytes it cannot read."""

    header, separator, payload = file_data.partition(",")
    media_type, *parameters = header.lower().removeprefix("data:").split(";")
    if not separator or not header.lower().startswith("data:") or "base64" not in parameters:
        return _with_bare_base64_text(file_data)
    if not media_type.strip().startswith("text/"):
        return None
    try:
        decoded: Final = base64.b64decode(payload)
    except ValueError:
        return file_data
    return _decoded_text(decoded, _charset(parameters))


def _with_bare_base64_text(file_data: str) -> str:
    """A value with no data URL header carries no media type, so it is scanned as sent, followed by its
    text when it is also base64 of UTF-8 text, which a provider may decode and read."""
    try:
        text: Final = base64.b64decode("".join(file_data.split()), validate=True).decode("utf-8")
    except ValueError:
        return file_data
    return f"{file_data}\n{text}" if text else file_data


def _charset(parameters: Sequence[str]) -> str:
    declared: Final = (
        value.strip().strip("\"'")
        for name, _, value in (item.partition("=") for item in parameters)
        if name.strip() == "charset"
    )
    return next(declared, "utf-8")


def _decoded_text(decoded: bytes, charset: str) -> str:
    try:
        return decoded.decode(charset, errors="replace")
    except (LookupError, ValueError):
        return decoded.decode("utf-8", errors="replace")


def _scannable_text(content: object) -> str:
    """Flatten a structured message's content into the single string the v1 detection endpoint takes.

    Image parts and a file's encoded bytes are dropped: the endpoint accepts one string, so they would only
    reach it as a stringified base64 blob or URL, which is not text the scanner can evaluate. A file part keeps
    its filename and file id, which are text the client chose, and its `file_data` when that is text: a
    base64 `text/*` data URL is decoded, and a value that is not a base64 data URL is scanned as sent.
    """

    if not isinstance(content, list):
        return str(content or "")

    parts: Final[Sequence[object]] = content
    scanned: Final = (_scannable_part(item) for item in parts)
    text_parts: Final = [part for part in scanned if part is not None]
    return str(text_parts or "")


async def _scan_each_response_text(
    scan: Callable[[GenericGuardrailAPIInputs], Awaitable[GenericGuardrailAPIInputs]],
    inputs: GenericGuardrailAPIInputs,
    input_type: Literal["request", "response"],
) -> GenericGuardrailAPIInputs:
    texts: Final = inputs.get("texts") or []
    if input_type != "response":
        return await scan(inputs)
    if len(texts) < 2:
        return _without_null_texts(await scan(inputs))
    scanned: Final = await asyncio.gather(*(scan(GenericGuardrailAPIInputs(texts=[text])) for text in texts))
    return {**inputs, "texts": [_scanned_text(result) for result in scanned]}


def _scanned_text(result: GenericGuardrailAPIInputs) -> str:
    return "".join(text for text in result.get("texts") or () if isinstance(text, str))


def _without_null_texts(result: GenericGuardrailAPIInputs) -> GenericGuardrailAPIInputs:
    texts: Final = result.get("texts")
    return result if texts is None else {**result, "texts": [text if isinstance(text, str) else "" for text in texts]}


def is_saas(host: str) -> bool:
    """Checks whether the connection is to the SaaS platform"""

    o: Final = urlparse(host)

    if o.hostname and o.hostname.endswith("hiddenlayer.ai"):
        return True

    return False


def _get_jwt(auth_url: str, api_id: str | None, api_key: str | None, timeout: float = _AUTH_TIMEOUT_SECONDS) -> str:
    token_url: Final = f"{auth_url}/oauth2/token?grant_type=client_credentials"

    resp: Final = requests.post(token_url, auth=HTTPBasicAuth(api_id, api_key), timeout=timeout)

    if not resp.ok:
        raise RuntimeError(
            f"Unable to get authentication credentials for the HiddenLayer API: {resp.status_code}: {resp.text}"
        )

    if "access_token" not in resp.json():
        raise RuntimeError(
            f"Unable to get authentication credentials for the HiddenLayer API - invalid response: {resp.json()}"
        )

    return _token_payload(resp)["access_token"]


class HiddenlayerGuardrail(CustomGuardrail):
    """Custom guardrail wrapper for HiddenLayer's safety checks."""

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
        ]

    def __init__(
        self,
        api_id: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        auth_url: str | None = None,
        **kwargs: Unpack[_CustomGuardrailOptions],
    ) -> None:
        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))
        self.hiddenlayer_client_id = api_id or os.getenv("HIDDENLAYER_CLIENT_ID")
        self.hiddenlayer_client_secret = api_key or os.getenv("HIDDENLAYER_CLIENT_SECRET")
        self.api_base = api_base or os.getenv("HIDDENLAYER_API_BASE") or "https://api.hiddenlayer.ai"
        self.jwt_token = None

        auth_url = auth_url or os.getenv("HIDDENLAYER_AUTH_URL") or "https://auth.hiddenlayer.ai"

        if is_saas(self.api_base):
            if not self.hiddenlayer_client_id:
                raise RuntimeError("`api_id` cannot be None when using the SaaS version of HiddenLayer.")

            if not self.hiddenlayer_client_secret:
                raise RuntimeError("`api_key` cannot be None when using the SaaS version of HiddenLayer.")

            ctor_timeout: Final = kwargs.get("timeout")
            auth_timeout: Final = ctor_timeout if isinstance(ctor_timeout, (int, float)) else _AUTH_TIMEOUT_SECONDS
            self.jwt_token = _get_jwt(
                auth_url=auth_url,
                api_id=self.hiddenlayer_client_id,
                api_key=self.hiddenlayer_client_secret,
                timeout=auth_timeout,
            )
            self.refresh_jwt_func = lambda: _get_jwt(
                auth_url=auth_url,
                api_id=self.hiddenlayer_client_id,
                api_key=self.hiddenlayer_client_secret,
                timeout=auth_timeout,
            )

        self._http_client = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)
        super().__init__(**kwargs)

    def supports_structured_messages(self) -> bool:
        return False

    def scans_each_text_separately(self) -> bool:
        return False

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        """Validate (and optionally redact) text via HiddenLayer before/after LLM calls."""

        # The model in the request and the response can be inconsistent
        # I.e request can specify gpt-4o-mini but the response from the server will be
        # gpt-4o-mini-2025-11-01. We need the model to be consistent so that inferences
        # will be grouped correctly on the Hiddenlayer side
        model_name: Final = logging_obj.model if logging_obj and logging_obj.model else "unknown"
        hl_request_metadata: Final = {"model": model_name}

        # We need the hiddenlayer project id and requester id on both the input and output
        # Since headers aren't available on the response back from the model, we get them
        # from the logging object. It ends up working out that on the request, we parse the
        # hiddenlayer params from the raw request and then retrieve those same headers
        # from the logger object on the response from the model.
        headers = _proxy_request_headers(request_data)
        if not headers and logging_obj and logging_obj.model_call_details:
            headers = _logged_request_headers(logging_obj)

        hl_request_metadata["requester_id"] = headers.get("hl-requester-id") or "LiteLLM"
        project_id: Final = headers.get("hl-project-id")
        scan: Final = partial(
            self._evaluate, project_id=project_id, hl_request_metadata=hl_request_metadata, input_type=input_type
        )
        return await _scan_each_response_text(scan, inputs, input_type)

    async def _evaluate(
        self,
        inputs: GenericGuardrailAPIInputs,
        *,
        project_id: str | None,
        hl_request_metadata: Mapping[str, str],
        input_type: Literal["request", "response"],
    ) -> GenericGuardrailAPIInputs:
        if scan_params := inputs.get("structured_messages"):
            last_msg: Final = scan_params[-1]
            result: _HiddenlayerResponse = await self._call_hiddenlayer(
                project_id,
                hl_request_metadata,
                {
                    "messages": [
                        {
                            "role": last_msg.get("role", "user"),
                            "content": _scannable_text(last_msg.get("content")),
                        }
                    ]
                },
                input_type,
            )
        elif text := inputs.get("texts"):
            result = await self._call_hiddenlayer(
                project_id,
                hl_request_metadata,
                {"messages": [{"role": "user", "content": text[-1]}]},
                input_type,
            )
        else:
            result = {}

        if result.get("evaluation", {}).get("action") == HiddenlayerAction.BLOCK:
            detected_reasons: Final = [
                entry.get("name", "unknown") for entry in result.get("analysis", []) if entry.get("detected")
            ]
            threat_level: Final = result.get("evaluation", {}).get("threat_level")
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Violated guardrail policy",
                    "hiddenlayer_guardrail_response": HiddenlayerMessages.BLOCK_MESSAGE.value,
                    "block_reasons": detected_reasons,
                    "threat_level": threat_level,
                },
            )

        if result.get("evaluation", {}).get("action") == HiddenlayerAction.REDACT:
            modified_data: Final = result.get("modified_data", {})
            if modified_data.get("input") and input_type == "request":
                last_content = modified_data["input"]["messages"][-1]["content"]
                if isinstance(last_content, list):
                    texts = [
                        item["text"] for item in last_content if isinstance(item, dict) and item.get("type") == "text"
                    ]
                    inputs["texts"] = texts if texts else [""]
                else:
                    inputs["texts"] = [last_content]
                inputs["structured_messages"] = modified_data["input"]["messages"]

            if modified_data.get("output") and input_type == "response":
                last_content = modified_data["output"]["messages"][-1]["content"]
                if isinstance(last_content, list):
                    texts = [
                        item["text"] for item in last_content if isinstance(item, dict) and item.get("type") == "text"
                    ]
                    inputs["texts"] = texts if texts else [""]
                else:
                    inputs["texts"] = [last_content]

        return inputs

    async def _call_hiddenlayer(
        self,
        project_id: str | None,
        metadata: Mapping[str, str],
        payload: Mapping[str, Sequence[Mapping[str, str]]],
        input_type: Literal["request", "response"],
    ) -> _HiddenlayerResponse:
        data: Final[dict[str, object]] = {"metadata": metadata}

        if input_type == "request":
            data["input"] = payload
        else:
            data["output"] = payload

        headers: Final = {
            "Content-Type": "application/json",
            "hl-runtime-edge-provider": "litellm",
            "hl-runtime-edge-provider-version": "1",
        }

        if project_id:
            headers["HL-Project-Id"] = project_id

        if self.jwt_token:
            headers["Authorization"] = f"Bearer {self.jwt_token}"

        try:
            response = await self._http_client.post(
                f"{self.api_base}/detection/v1/interactions",
                json=data,
                headers=headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            result: _HiddenlayerResponse = _interaction_body(response)

            verbose_proxy_logger.debug("Hiddenlayer reponse: %s", result)

            return result
        except HTTPStatusError as e:
            # Try the request again by refreshing the jwt if we get 401
            # since the Hiddenlayer jwt timeout is an hour and this is
            # a long lived session application
            if e.response.status_code == 401 and self.jwt_token is not None:
                verbose_proxy_logger.debug(
                    "Unable to authenticate to Hiddenlayer, JWT token is invalid or expired, trying to refresh the token."
                )
                self.jwt_token = await asyncio.to_thread(self.refresh_jwt_func)
                headers["Authorization"] = f"Bearer {self.jwt_token}"
                response = await self._http_client.post(
                    f"{self.api_base}/detection/v1/interactions",
                    json=data,
                    headers=headers,
                    timeout=self.timeout,
                )
            else:
                raise e

            response.raise_for_status()
            result = _interaction_body(response)

            verbose_proxy_logger.debug("Hiddenlayer reponse: %s", result)
            return result

    @staticmethod
    def get_config_model() -> type[GuardrailConfigModel[BaseModel]] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.hiddenlayer import (
            HiddenlayerGuardrailConfigModel,
        )

        return HiddenlayerGuardrailConfigModel


class HiddenlayerGuardrailV2(CustomGuardrail):
    """Custom guardrail wrapper for HiddenLayer's safety checks."""

    def __init__(
        self,
        api_id: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        auth_url: str | None = None,
        **kwargs: Unpack[_CustomGuardrailOptions],
    ) -> None:
        self.hiddenlayer_client_id = api_id or os.getenv("HIDDENLAYER_CLIENT_ID")
        self.hiddenlayer_client_secret = api_key or os.getenv("HIDDENLAYER_CLIENT_SECRET")
        self.api_base = api_base or os.getenv("HIDDENLAYER_API_BASE") or "https://api.hiddenlayer.ai"
        self.jwt_token = None

        auth_url = auth_url or os.getenv("HIDDENLAYER_AUTH_URL") or "https://auth.hiddenlayer.ai"

        if is_saas(self.api_base):
            if not self.hiddenlayer_client_id:
                raise RuntimeError("`api_id` cannot be None when using the SaaS version of HiddenLayer.")

            if not self.hiddenlayer_client_secret:
                raise RuntimeError("`api_key` cannot be None when using the SaaS version of HiddenLayer.")

            ctor_timeout: Final = kwargs.get("timeout")
            auth_timeout: Final = ctor_timeout if isinstance(ctor_timeout, (int, float)) else _AUTH_TIMEOUT_SECONDS
            self.jwt_token = _get_jwt(
                auth_url=auth_url,
                api_id=self.hiddenlayer_client_id,
                api_key=self.hiddenlayer_client_secret,
                timeout=auth_timeout,
            )
            self.refresh_jwt_func = lambda: _get_jwt(
                auth_url=auth_url,
                api_id=self.hiddenlayer_client_id,
                api_key=self.hiddenlayer_client_secret,
                timeout=auth_timeout,
            )

        self._http_client = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)
        super().__init__(**kwargs)

    def supports_structured_messages(self) -> bool:
        return False

    def scans_each_text_separately(self) -> bool:
        return False

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        """Validate (and optionally redact) text via HiddenLayer before/after LLM calls."""

        # We need the hiddenlayer project id and requester id on both the input and output
        # Since headers aren't available on the response back from the model, we get them
        # from the logging object. It ends up working out that on the request, we parse the
        # hiddenlayer params from the raw request and then retrieve those same headers
        # from the logger object on the response from the model.
        headers = _proxy_request_headers(request_data)
        if not headers and logging_obj and logging_obj.model_call_details:
            headers = _logged_request_headers(logging_obj)

        # put our roundtrip id in the header to the model so we get it on the way back from the model
        if "hl-roundtrip-id" not in headers:
            proxy_req: Final = _proxy_server_request(request_data)
            if proxy_req is not None and "headers" in proxy_req:
                proxy_req["headers"]["hl-roundtrip-id"] = str(uuid4())
                headers["hl-roundtrip-id"] = proxy_req["headers"]["hl-roundtrip-id"]

        hl_headers: Final = {h.lower(): v for h, v in headers.items() if h.lower().startswith("hl-")}

        if "hl-requester-id" not in hl_headers:
            hl_headers["hl-requester-id"] = "LiteLLM"

        scan: Final = partial(self._evaluate, input_type=input_type, hl_headers=hl_headers)
        return await _scan_each_response_text(scan, inputs, input_type)

    async def _evaluate(
        self,
        inputs: GenericGuardrailAPIInputs,
        *,
        input_type: Literal["request", "response"],
        hl_headers: Mapping[str, str],
    ) -> GenericGuardrailAPIInputs:
        payload: _HiddenlayerV2Payload
        if input_type == "request":
            payload = {
                "messages": inputs.get("structured_messages"),
                "model": inputs.get("model"),
                "tools": inputs.get("tools"),
            }
        else:
            if inputs.get("texts"):
                payload = {
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": (inputs["texts"][0] if inputs.get("texts") else ""),
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
            elif tool_calls := inputs.get("tool_calls"):
                payload = tool_calls
            else:
                payload = {}

        response: Final = await self._call_hiddenlayer(payload, input_type, hl_headers)
        output: Final = response.json()
        output_view: Final[_HiddenlayerV2OutputView] = {"evaluation": output}
        evaluated_output: Final = output_view["evaluation"]

        if _header_value(response.headers, "hl-runtime-action", "").lower() == "block":
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Violated guardrail policy",
                    "hiddenlayer_guardrail_response": HiddenlayerMessages.BLOCK_MESSAGE.value,
                },
            )

        new_texts: Final[list[str]] = []
        if input_type == "request":
            inputs["structured_messages"] = output

            modified_messages: Final[Sequence[_HiddenlayerOutputMessage]] = evaluated_output.get("messages", [])
            for message in modified_messages:
                content = message.get("content", "")
                if isinstance(content, list):
                    text_parts = [
                        item["text"] for item in content if isinstance(item, dict) and item.get("type") == "text"
                    ]
                    if text_parts:
                        new_texts.append(" ".join(text_parts))
                elif content:
                    new_texts.append(content)

            inputs["texts"] = new_texts

        elif input_type == "response" and inputs.get("texts"):
            redacted_choices: Final[Sequence[_HiddenlayerChoice]] = evaluated_output.get("choices", [{}])
            inputs["texts"] = [redacted_choices[-1].get("message", {}).get("content", "")]
        elif input_type == "response" and inputs.get("tool_calls"):
            inputs["tool_calls"] = output

        return inputs

    async def _call_hiddenlayer(
        self,
        payload: _HiddenlayerV2Payload,
        input_type: Literal["request", "response"],
        hl_headers: Mapping[str, str],
    ) -> httpx.Response:
        if input_type == "request":
            path = "detection/v2/request-evaluations"
        else:
            path = "detection/v2/response-evaluations"

        headers: Final = {
            "Content-Type": "application/json",
            "hl-runtime-edge-provider": "litellm",
            "hl-runtime-edge-provider-version": "2",
        }
        if self.jwt_token:
            headers["Authorization"] = f"Bearer {self.jwt_token}"

        headers.update(hl_headers)

        try:
            response = await self._http_client.post(
                f"{self.api_base}/{path}",
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
            response.raise_for_status()

            verbose_proxy_logger.debug("Hiddenlayer reponse: %s", response)

            return response
        except HTTPStatusError as e:
            # Try the request again by refreshing the jwt if we get 401
            # since the Hiddenlayer jwt timeout is an hour and this is
            # a long lived session application
            if e.response.status_code == 401 and self.jwt_token is not None:
                verbose_proxy_logger.debug(
                    "Unable to authenticate to Hiddenlayer, JWT token is invalid or expired, trying to refresh the token."
                )
                self.jwt_token = await asyncio.to_thread(self.refresh_jwt_func)
                headers["Authorization"] = f"Bearer {self.jwt_token}"
                response = await self._http_client.post(
                    f"{self.api_base}/{path}",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
            else:
                raise e

            response.raise_for_status()

            verbose_proxy_logger.debug("Hiddenlayer reponse: %s", response)
            return response

    @staticmethod
    def get_config_model() -> type[GuardrailConfigModel[BaseModel]] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.hiddenlayer import (
            HiddenlayerGuardrailConfigModel,
        )

        return HiddenlayerGuardrailConfigModel
