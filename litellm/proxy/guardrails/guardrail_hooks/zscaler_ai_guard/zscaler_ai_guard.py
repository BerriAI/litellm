# +-------------------------------------------------------------+
#
#           Use Zscaler AI Guard for your LLM calls
#
# +-------------------------------------------------------------+
import os
from collections.abc import Mapping, Sequence
from itertools import chain, dropwhile, takewhile
from typing import TYPE_CHECKING, Final, Literal, Optional, cast  # noqa: TID251  # Preserve unchecked metadata.

from fastapi import HTTPException
from pydantic import ConfigDict, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.llms.base_llm.guardrail_translation.utils import (
    effective_scan_only_tool_results_for_guardrail,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.proxy.mcp_server.utils import json_unrewritable_labels
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    import httpx

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.guardrails import LitellmParams
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.types.proxy.guardrails.guardrail_hooks.zscaler_ai_guard import (
        ZscalerAIGuardConfigModel,
        ZscalerAIGuardStreamingParams,
    )

DEFAULT_GUARDRAIL_TIMEOUT: Final = 5.0
_ZSCALER_RESPONSE: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(strict=True))


class ZscalerAIGuard(CustomGuardrail):
    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.pre_mcp_call,
            GuardrailEventHooks.during_mcp_call,
            GuardrailEventHooks.post_mcp_call,
        ]

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        policy_id: int | None = None,
        send_user_api_key_alias: bool | None = None,
        send_user_api_key_user_id: bool | None = None,
        send_user_api_key_team_id: bool | None = None,
        timeout: float | None = None,
        streaming: "ZscalerAIGuardStreamingParams | None" = None,
        async_handler: AsyncHTTPHandler | None = None,
        **kwargs,
    ):
        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))
        self.optional_params = kwargs
        self.zscaler_ai_guard_url = api_base or os.getenv(
            "ZSCALER_AI_GUARD_URL",
            "https://api.us1.zseclipse.net/v1/detection/execute-policy",
        )
        self.policy_id = policy_id if policy_id is not None else int(os.getenv("ZSCALER_AI_GUARD_POLICY_ID", -1))
        self.api_key = api_key or os.getenv("ZSCALER_AI_GUARD_API_KEY")
        self.send_user_api_key_alias = (
            send_user_api_key_alias
            if send_user_api_key_alias is not None
            else os.getenv("SEND_USER_API_KEY_ALIAS", "False").lower() in ("true", "1")
        )
        self.send_user_api_key_user_id = (
            send_user_api_key_user_id
            if send_user_api_key_user_id is not None
            else os.getenv("SEND_USER_API_KEY_USER_ID", "False").lower() in ("true", "1")
        )
        self.send_user_api_key_team_id = (
            send_user_api_key_team_id
            if send_user_api_key_team_id is not None
            else os.getenv("SEND_USER_API_KEY_TEAM_ID", "False").lower() in ("true", "1")
        )
        verbose_proxy_logger.debug(
            "send_user_api_key_alias: %s, \n            send_user_api_key_user_id:%s, \n            send_user_api_key_team_id:%s",
            self.send_user_api_key_alias,
            self.send_user_api_key_user_id,
            self.send_user_api_key_team_id,
        )

        super().__init__(**kwargs)
        self.timeout = self._resolve_timeout(timeout)
        self.async_handler: Final = async_handler
        if streaming is not None:
            self._apply_streaming_settings(streaming)

        verbose_proxy_logger.debug("ZscalerAIGuard Initializing ...")

    @staticmethod
    def _resolve_timeout(timeout: float | None) -> float:
        """
        Resolve the effective per-request timeout, falling back to the default
        when it is unset or non-positive.
        """
        if timeout is None:
            return DEFAULT_GUARDRAIL_TIMEOUT

        if timeout <= 0:
            verbose_proxy_logger.warning(
                "Ignoring non-positive Zscaler AI Guard timeout %s, using %s seconds",
                timeout,
                DEFAULT_GUARDRAIL_TIMEOUT,
            )
            return DEFAULT_GUARDRAIL_TIMEOUT

        return timeout

    def _apply_streaming_settings(self, streaming: "ZscalerAIGuardStreamingParams") -> None:
        if streaming.streaming_buffer_until_moderated is not None:
            self.streaming_buffer_until_moderated: bool = streaming.streaming_buffer_until_moderated
        if streaming.streaming_buffer_release_on_scan is not None:
            self.streaming_buffer_release_on_scan: bool = streaming.streaming_buffer_release_on_scan
        if streaming.streaming_end_of_stream_only is not None:
            self.streaming_end_of_stream_only: bool = streaming.streaming_end_of_stream_only
        if streaming.streaming_sampling_rate is not None:
            self.streaming_sampling_rate: int = streaming.streaming_sampling_rate
        if streaming.streaming_scan_in_background is not None:
            self.streaming_scan_in_background: bool = streaming.streaming_scan_in_background

    def update_in_memory_litellm_params(self, litellm_params: "LitellmParams") -> None:
        super().update_in_memory_litellm_params(litellm_params)
        self.timeout = self._resolve_timeout(litellm_params.timeout)

    @staticmethod
    def _resolve_request_user(request_data: Mapping[str, object]) -> str | None:
        request_user: Final = request_data.get("user")
        return request_user if isinstance(request_user, str) and request_user else None

    @staticmethod
    def _resolve_metadata_value(request_data: dict | None, key: str) -> str | None:
        """
        Resolve metadata value from request_data, checking both metadata locations.

        During pre-call: metadata is at request_data["metadata"][key]
        During post-call: metadata is at request_data["litellm_metadata"][key]
            (set by transform_user_api_key_dict_to_metadata which prefixes keys with 'user_api_key_')

        Also handles key name mapping for UserAPIKeyAuth fields:
            - key_alias -> user_api_key_key_alias (in litellm_metadata)
            - user_id -> user_api_key_user_id
            - team_id -> user_api_key_team_id
        """
        if request_data is None:
            return None

        # Check litellm_metadata first (set during post-call by guardrail framework)
        litellm_metadata: Final = request_data.get("litellm_metadata", {})
        if litellm_metadata:
            value = litellm_metadata.get(key)
            if value is not None:
                return str(value).strip()
            # Handle key_alias -> user_api_key_key_alias mapping
            # transform_user_api_key_dict_to_metadata prefixes "key_alias" -> "user_api_key_key_alias"
            if key == "user_api_key_alias":
                value = litellm_metadata.get("user_api_key_key_alias")
                if value is not None:
                    return str(value).strip()

        # Then check regular metadata (set during pre-call by proxy_server)
        metadata: Final = request_data.get("metadata", {})
        if metadata:
            value = metadata.get(key)
            if value is not None:
                return str(value).strip()

        return None

    async def apply_mcp_result_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: guardrails record their scan in the request data
        user_api_key_dict: "UserAPIKeyAuth | None",
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        return await self.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="response",
            logging_obj=logging_obj,
            policy_auth=user_api_key_dict,
        )

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: "GenericGuardrailAPIInputs",
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
        *,
        policy_auth: "UserAPIKeyAuth | None" = None,
    ) -> "GenericGuardrailAPIInputs":
        """
        Apply Zscaler AI Guard guardrail to batch of texts.

        Args:
            inputs: Dictionary containing texts and optional images
            request_data: Request data dictionary containing metadata
            input_type: Whether this is a "request" or "response"
            logging_obj: Optional logging object
            policy_auth: Effective authenticated key and team for an MCP result

        Returns:
            GenericGuardrailAPIInputs - texts unchanged if passed, images unchanged

        Raises:
            Exception: If content is blocked by Zscaler AI Guard
        """

        texts: Final = inputs.get("texts", [])
        try:
            verbose_proxy_logger.debug("ZscalerAIGuard: Checking %s text(s)", len(texts))
            metadata: Final = cast(  # cast-ok: keep malformed policy metadata behavior.
                "Mapping[str, object]", request_data.get("metadata", {})
            )

            user_api_key_metadata: Final = cast(  # cast-ok: keep malformed policy metadata behavior.
                "Mapping[str, object]",
                (policy_auth.metadata if policy_auth is not None else metadata.get("user_api_key_metadata", {})) or {},
            )
            team_metadata: Final = cast(  # cast-ok: keep malformed policy metadata behavior.
                "Mapping[str, object]",
                (
                    policy_auth.team_metadata
                    if policy_auth is not None
                    else (
                        metadata.get("team_metadata", {})
                        or (metadata.get("user_api_key_team_metadata", {}) if "mcp_tool_name" in request_data else {})
                    )
                )
                or {},
            )

            # Precedence for policy_id:
            # 1. metadata.zguard_policy_id # request level
            # 2. user_api_key_metadata.zguard_policy_id # Key level
            # 3. team_metadata.zguard_policy_id # Team level
            # 4. self.policy_id (from environment) # Global
            policy_id: Final = (
                metadata.get("zguard_policy_id")
                if "zguard_policy_id" in metadata
                else (
                    user_api_key_metadata.get("zguard_policy_id")
                    if "zguard_policy_id" in user_api_key_metadata
                    else (
                        team_metadata.get("zguard_policy_id") if "zguard_policy_id" in team_metadata else self.policy_id
                    )
                )
            )
            verbose_proxy_logger.info("policy_id applied: %s", policy_id)

            kwargs: Final[dict[str, str]] = {}
            if self.send_user_api_key_alias:
                kwargs["user_api_key_alias"] = self._resolve_metadata_value(request_data, "user_api_key_alias") or "N/A"
            if self.send_user_api_key_team_id:
                kwargs["user_api_key_team_id"] = (
                    self._resolve_metadata_value(request_data, "user_api_key_team_id") or "N/A"
                )
            if self.send_user_api_key_user_id:
                kwargs["user_api_key_user_id"] = (
                    self._resolve_metadata_value(request_data, "user_api_key_user_id") or "N/A"
                )
            verbose_proxy_logger.debug("inside apply_guardrail kwargs: %s", kwargs)

            user_for_payload: Final = self._resolve_request_user(request_data)

            zscaler_ai_guard_result = None
            direction: Final = "OUT" if input_type == "response" else "IN"
            verbose_proxy_logger.debug("direction: %s", direction)
            mcp_request: Final = cast(  # cast-ok: preserve the legacy request shape.
                "Mapping[str, object]", request_data
            )
            tool_name: Final = mcp_request.get("mcp_tool_name")
            arguments: Final = (
                mcp_request.get("mcp_arguments") or mcp_request.get("arguments")
                if input_type == "request" and isinstance(tool_name, str) and tool_name
                else None
            )
            content: Final = self._content_to_scan(inputs, input_type, tool_name, arguments)
            if content:
                zscaler_ai_guard_result = await self.make_zscaler_ai_guard_api_call(
                    zscaler_ai_guard_url=self.zscaler_ai_guard_url,
                    api_key=self.api_key,
                    policy_id=policy_id,
                    direction=direction,
                    content=content,
                    user=user_for_payload,
                    **kwargs,
                )
                verbose_proxy_logger.debug("response from zscaler ai guards: %s", zscaler_ai_guard_result)
            if zscaler_ai_guard_result and zscaler_ai_guard_result.get("action") == "BLOCK":
                blocking_info: Final = zscaler_ai_guard_result.get("zscaler_ai_guard_response")
                error_message = f"Content blocked by Zscaler AI Guard: {self.extract_blocking_info(blocking_info)}"
                raise HTTPException(status_code=400, detail={"error": error_message})
        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.error("ZscalerAIGuard: Failed to apply guardrail: %s", str(e))
            raise e

        verbose_proxy_logger.debug("ZscalerAIGuard: Successfully applied guardrail.")
        return inputs

    def _content_to_scan(
        self,
        inputs: GenericGuardrailAPIInputs,
        input_type: Literal["request", "response"],
        tool_name: object,
        arguments: object,
    ) -> str | None:
        structured_messages: Final = inputs.get("structured_messages") or []
        scans_last_user_turn: Final = (
            input_type == "request"
            and not effective_scan_only_tool_results_for_guardrail(self)
            and any("content" in message for message in structured_messages)
        )
        texts: Final = (
            self._last_user_turn_texts(structured_messages) if scans_last_user_turn else inputs.get("texts", [])
        )
        if input_type == "request" and isinstance(tool_name, str) and tool_name:
            labels: Final = json_unrewritable_labels(arguments)
            return " ".join((*texts, tool_name, *(labels or ())))
        return " ".join(texts) if texts else None

    @staticmethod
    def _last_user_turn_texts(messages: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
        from_last_user_message: Final = dropwhile(lambda message: message.get("role") != "user", reversed(messages))
        last_user_turn: Final = tuple(takewhile(lambda message: message.get("role") == "user", from_last_user_message))
        texts: Final = tuple(chain.from_iterable(map(ZscalerAIGuard._content_texts, reversed(last_user_turn))))
        return texts if any(text.strip() for text in texts) else ()

    @staticmethod
    def _content_texts(message: Mapping[str, object]) -> tuple[str, ...]:
        content: Final = message.get("content")
        if isinstance(content, str):
            return (content,)
        parts: Final = (as_str_mapping(part) for part in as_object_list(content) or ())
        return tuple(text for part in parts if part is not None and isinstance(text := part.get("text"), str))

    def extract_blocking_info(self, response):
        """
        Extracts transaction ID and blocking detector details from a response.
        """
        transaction_id: Final = response.get("transactionId", None)

        # Find which detectors are invoked and blocking
        blocking_detectors: Final = []
        detector_responses: Final = response.get("detectorResponses", {})
        for detector, details in detector_responses.items():
            if details.get("action") == "BLOCK":
                blocking_detectors.append(detector)

        return {
            "transactionId": transaction_id,
            "blockingDetectors": blocking_detectors,
        }

    def _create_user_facing_error(self, reason: str) -> Mapping[str, str]:
        """
        create an error dictionary that return to use
        """
        return {
            "error_type": "Zscaler AI Guard Error",
            "reason": reason,
        }

    def _prepare_headers(self, api_key: str | None, **kwargs: str) -> dict[str, str]:
        headers: Final = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        extra_headers: Final = headers.copy()
        if self.send_user_api_key_alias:
            verbose_proxy_logger.debug("kwargs: %s", kwargs)
            user_api_key_alias: Final = kwargs.get("user_api_key_alias", "N/A")
            verbose_proxy_logger.debug("kwargs user_api_key_alias: %s", user_api_key_alias)
            extra_headers.update({"user-api-key-alias": user_api_key_alias})

        if self.send_user_api_key_team_id:
            user_api_key_team_id: Final = kwargs.get("user_api_key_team_id", "N/A")
            extra_headers.update({"user-api-key-team-id": user_api_key_team_id})

        if self.send_user_api_key_user_id:
            user_api_key_user_id: Final = kwargs.get("user_api_key_user_id", "N/A")
            extra_headers.update({"user-api-key-user-id": user_api_key_user_id})

        verbose_proxy_logger.debug("extra_headers: %s", extra_headers)
        return extra_headers

    async def _send_request(self, url: str, headers: dict[str, str], data: dict[str, object]):
        async_client: Final = (
            self.async_handler
            if self.async_handler is not None
            else get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
        )

        response: Final = await async_client.post(
            f"{url}",
            headers=headers,
            json=data,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response

    def _handle_response(self, response: "httpx.Response", direction: str) -> Mapping[str, object]:
        # Raise exceptions on critical errors to stop the request
        if response.status_code == 429:  # Rate limit
            verbose_proxy_logger.error("Zscaler AI Guard rate limit reached. Blocking request.")
            user_facing_error = self._create_user_facing_error("Rate limit reached. status_code: 429")
            # This exception will be caught by the proxy and returned to the user
            raise HTTPException(status_code=500, detail=user_facing_error)

        if response.status_code >= 500:  # Server error
            verbose_proxy_logger.error(
                "Zscaler AI Guard service is unavailable (Status: %s). Blocking request.", response.status_code
            )
            user_facing_error = self._create_user_facing_error(f"Service is unavailable (HTTP {response.status_code})")
            raise HTTPException(status_code=500, detail=user_facing_error)

        if response.status_code == 200:
            json_response: Final = _ZSCALER_RESPONSE.validate_python(response.json())
            statusCode_in_response: Final = json_response.get("statusCode", None)
            if statusCode_in_response == 200:
                guardrail_result: Final = json_response.get("action", None)
                verbose_proxy_logger.info("Zscaler AI Guard response: %s", json_response)

                if guardrail_result == "BLOCK":
                    verbose_proxy_logger.info(
                        "Violated Zscaler AI Guard guardrail policy. zscaler_ai_guard_response: %s", json_response
                    )
                    return {
                        "action": "BLOCK",
                        "zscaler_ai_guard_response": json_response,
                    }
                elif guardrail_result == "ALLOW" or guardrail_result == "DETECT":
                    verbose_proxy_logger.debug(
                        "%s is allowed by Zscaler AI Guard. guardrail_result: %s", direction, guardrail_result
                    )
                    return {
                        "action": "ALLOW",
                        "zscaler_ai_guard_response": json_response,
                        "direction": direction,
                    }
                else:
                    verbose_proxy_logger.error(
                        "Action field in response is %s, expecting 'ALLOW', 'BLOCK' or 'DETECT'", guardrail_result
                    )
                    user_facing_error = self._create_user_facing_error(
                        f"Action field in response is {guardrail_result}, expecting 'ALLOW', 'BLOCK' or 'DETECT'"
                    )
                    raise HTTPException(status_code=500, detail=user_facing_error)
            else:
                errorMsg: Final = json_response.get("errorMsg", None)
                verbose_proxy_logger.error("statusCode in response: %s, errorMsg: %s", statusCode_in_response, errorMsg)
                user_facing_error = self._create_user_facing_error(
                    f"statusCode in response: {statusCode_in_response}, errorMsg: {errorMsg}"
                )
                raise HTTPException(status_code=500, detail=user_facing_error)
        else:
            verbose_proxy_logger.error("Zscaler AI Guard status_code - %s", response.status_code)
            user_facing_error = self._create_user_facing_error(f"Response status code: {response.status_code}")
            raise HTTPException(status_code=response.status_code, detail=user_facing_error)

    async def make_zscaler_ai_guard_api_call(
        self,
        zscaler_ai_guard_url: str,
        api_key: str | None,
        policy_id,
        direction: str,
        content: str,
        user: str | None = None,
        **kwargs: str,
    ) -> Mapping[str, object]:
        """
        Makes an API call to the Zscaler AI Guard service and handles retries, errors, and response parsing.
        """

        extra_headers: Final = self._prepare_headers(api_key, **kwargs)

        data: Final[dict[str, object]] = {
            "direction": direction,
            "content": content,
        }
        # Only include policyId when explicitly configured (policy_id >= 1)
        # When policy_id is None, 0, or -1 (default), use resolve-and-execute-policy which infers
        # the policy from headers (e.g., user-api-key-alias)
        if policy_id is not None and policy_id >= 1:
            data["policyId"] = policy_id
        if user:
            data["user"] = user
        try:
            response: Final = await self._send_request(zscaler_ai_guard_url, extra_headers, data)
            return self._handle_response(response, direction)
        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.error("%s. Blocking request.", e)
            user_facing_error: Final = self._create_user_facing_error(f"{e}")
            raise HTTPException(status_code=500, detail=user_facing_error)

    @staticmethod
    def get_config_model() -> "type[ZscalerAIGuardConfigModel]":
        from litellm.types.proxy.guardrails.guardrail_hooks.zscaler_ai_guard import (
            ZscalerAIGuardConfigModel,
        )

        return ZscalerAIGuardConfigModel
