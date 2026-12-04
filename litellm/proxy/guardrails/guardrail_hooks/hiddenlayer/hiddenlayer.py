from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeVar
from urllib.parse import urlparse
from uuid import uuid4

import httpx
import requests
from fastapi import HTTPException
from httpx import HTTPStatusError
from requests.auth import HTTPBasicAuth
from typing_extensions import ReadOnly, TypedDict, Unpack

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


def _v1_block_exception(result: _HiddenlayerResponse) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail={
            "error": "Violated guardrail policy",
            "hiddenlayer_guardrail_response": HiddenlayerMessages.BLOCK_MESSAGE.value,
            "block_reasons": [
                entry.get("name", "unknown") for entry in result.get("analysis", []) if entry.get("detected")
            ],
            "threat_level": result.get("evaluation", {}).get("threat_level"),
        },
    )


def _redacted_output(result: _HiddenlayerResponse, original: str) -> str:
    if result.get("evaluation", {}).get("action") != HiddenlayerAction.REDACT:
        return original
    output: Final = result.get("modified_data", {}).get("output")
    if not output:
        return original
    content: Final = output["messages"][-1]["content"]
    if isinstance(content, str):
        return content
    return " ".join(part.get("text", "") for part in content if part.get("type") == "text")


def _v2_block_exception() -> HTTPException:
    return HTTPException(
        status_code=400,
        detail={
            "error": "Violated guardrail policy",
            "hiddenlayer_guardrail_response": HiddenlayerMessages.BLOCK_MESSAGE.value,
        },
    )


def _is_blocked(response: httpx.Response) -> bool:
    return _header_value(response.headers, "hl-runtime-action", "").lower() == "block"


_Outcome = TypeVar("_Outcome")


def _successes(outcomes: Sequence[_Outcome | BaseException]) -> tuple[_Outcome, ...]:
    return tuple(outcome for outcome in outcomes if not isinstance(outcome, BaseException))


def _first_failure(outcomes: Sequence[object]) -> BaseException | None:
    return next((outcome for outcome in outcomes if isinstance(outcome, BaseException)), None)


def _mask_left_unplaced(texts: Sequence[str], masked_texts: Sequence[str], masked_reply: str) -> bool:
    return any(
        text not in masked_reply and masked not in masked_reply
        for text, masked in zip(texts, masked_texts, strict=True)
    )


def _unmaskable_reply(block: HTTPException) -> HTTPException:
    verbose_proxy_logger.warning(
        "HiddenLayer asked to mask the reply but could not mask each of its parts, so the reply is blocked"
    )
    return block


class _V2EvaluationSource(Protocol):
    """Response view that decodes the HiddenLayer v2 evaluation body with the shape this guardrail reads."""

    def json(self) -> _HiddenlayerV2Output: ...


def _last_choice_content(response: _V2EvaluationSource) -> str:
    return response.json().get("choices", [{}])[-1].get("message", {}).get("content", "")


def _assistant_reply(text: str) -> _HiddenlayerV2Payload:
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def _is_image_part(item: object) -> bool:
    """Whether a structured-message content part carries an image rather than text."""

    if not isinstance(item, Mapping):
        return False

    part: Final[Mapping[object, object]] = item
    return part.get("type") == "image_url"


def _scannable_text(content: object) -> str:
    """Flatten a structured message's content into the single string the v1 detection endpoint takes.

    Image parts are dropped: the endpoint accepts one string, so an image would only reach it as
    its stringified source (a base64 blob or a URL), which is not text the scanner can evaluate.
    """

    if not isinstance(content, list):
        return str(content or "")

    parts: Final[Sequence[object]] = content
    text_parts: Final = [item for item in parts if not _is_image_part(item)]
    return str(text_parts or "")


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
        elif (response_texts := inputs.get("texts")) and input_type == "response":
            return await self._scan_response_texts(project_id, hl_request_metadata, inputs, response_texts)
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
            raise _v1_block_exception(result)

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

    async def _scan_response_texts(
        self,
        project_id: str | None,
        metadata: Mapping[str, str],
        inputs: GenericGuardrailAPIInputs,
        texts: Sequence[str],
    ) -> GenericGuardrailAPIInputs:
        whole_text: Final = "\n".join(texts)
        whole: Final = await self._call_hiddenlayer(
            project_id, metadata, {"messages": [{"role": "user", "content": whole_text}]}, "response"
        )
        action: Final = whole.get("evaluation", {}).get("action")
        if action == HiddenlayerAction.BLOCK:
            raise _v1_block_exception(whole)
        if action != HiddenlayerAction.REDACT:
            return inputs
        if len(texts) == 1:
            return {**inputs, "texts": [_redacted_output(whole, texts[0])]}
        return await self._scan_each_response_text(
            project_id, metadata, inputs, texts, whole, _redacted_output(whole, whole_text)
        )

    async def _scan_each_response_text(
        self,
        project_id: str | None,
        metadata: Mapping[str, str],
        inputs: GenericGuardrailAPIInputs,
        texts: Sequence[str],
        whole: _HiddenlayerResponse,
        masked_reply: str,
    ) -> GenericGuardrailAPIInputs:
        outcomes: Final = await asyncio.gather(
            *(
                self._call_hiddenlayer(
                    project_id, metadata, {"messages": [{"role": "user", "content": text}]}, "response"
                )
                for text in texts
            ),
            return_exceptions=True,
        )
        results: Final = _successes(outcomes)
        blocked: Final = next(
            (result for result in results if result.get("evaluation", {}).get("action") == HiddenlayerAction.BLOCK),
            None,
        )
        if blocked is not None:
            raise _v1_block_exception(blocked)
        failure: Final = _first_failure(outcomes)
        if failure is not None:
            raise failure
        masked_texts: Final = tuple(_redacted_output(result, text) for text, result in zip(texts, results, strict=True))
        if _mask_left_unplaced(texts, masked_texts, masked_reply):
            raise _unmaskable_reply(_v1_block_exception(whole))
        return {**inputs, "texts": list(masked_texts)}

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

        payload: _HiddenlayerV2Payload
        if input_type == "request":
            payload = {
                "messages": inputs.get("structured_messages"),
                "model": inputs.get("model"),
                "tools": inputs.get("tools"),
            }
        elif response_texts := inputs.get("texts"):
            return await self._evaluate_response_texts(inputs, response_texts, hl_headers)
        elif tool_calls := inputs.get("tool_calls"):
            payload = tool_calls
        else:
            payload = {}

        response: Final = await self._call_hiddenlayer(payload, input_type, hl_headers)
        output: Final = response.json()
        output_view: Final[_HiddenlayerV2OutputView] = {"evaluation": output}
        evaluated_output: Final = output_view["evaluation"]

        if _is_blocked(response):
            raise _v2_block_exception()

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

        elif input_type == "response" and inputs.get("tool_calls"):
            inputs["tool_calls"] = output

        return inputs

    async def _evaluate_response_texts(
        self,
        inputs: GenericGuardrailAPIInputs,
        texts: Sequence[str],
        hl_headers: Mapping[str, str],
    ) -> GenericGuardrailAPIInputs:
        whole_text: Final = "\n".join(texts)
        whole: Final = await self._call_hiddenlayer(_assistant_reply(whole_text), "response", hl_headers)
        if _is_blocked(whole):
            raise _v2_block_exception()
        if len(texts) == 1:
            return {**inputs, "texts": [_last_choice_content(whole)]}
        masked_reply: Final = _last_choice_content(whole)
        if masked_reply == whole_text:
            return inputs
        return await self._evaluate_each_response_text(inputs, texts, hl_headers, masked_reply)

    async def _evaluate_each_response_text(
        self,
        inputs: GenericGuardrailAPIInputs,
        texts: Sequence[str],
        hl_headers: Mapping[str, str],
        masked_reply: str,
    ) -> GenericGuardrailAPIInputs:
        outcomes: Final = await asyncio.gather(
            *(self._call_hiddenlayer(_assistant_reply(text), "response", hl_headers) for text in texts),
            return_exceptions=True,
        )
        responses: Final = _successes(outcomes)
        if any(_is_blocked(response) for response in responses):
            raise _v2_block_exception()
        failure: Final = _first_failure(outcomes)
        if failure is not None:
            raise failure
        masked_texts: Final = tuple(_last_choice_content(response) for response in responses)
        if _mask_left_unplaced(texts, masked_texts, masked_reply):
            raise _unmaskable_reply(_v2_block_exception())
        return {**inputs, "texts": list(masked_texts)}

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
