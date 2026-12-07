import asyncio
from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import Final, Literal

import httpx

from litellm._uuid import uuid4
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.guardrails import GuardrailEventHooks, Mode
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import GenericGuardrailAPIInputs

from .policy import Findings, MCPDataProtectionConfig, MCPDataProtectionPolicy, output_values


def _string(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _review_context(request_data: Mapping[str, object], auth: object) -> Mapping[str, str | None]:
    metadata: Final = as_str_mapping(request_data.get("mcp_tool_call_metadata")) or {}
    qualified_name: Final = _string(metadata.get("namespaced_tool_name")) or ""
    server, _, tool = qualified_name.rpartition("/")
    authenticated: Final = auth if isinstance(auth, UserAPIKeyAuth) else None
    key: Final = authenticated.api_key if authenticated is not None else None
    return {
        "server": _string(metadata.get("mcp_server_name")) or server or None,
        "tool": _string(metadata.get("name")) or tool or _string(request_data.get("mcp_tool_name")),
        "key_alias": authenticated.key_alias if authenticated is not None else None,
        "key_fingerprint": sha256(key.encode()).hexdigest() if key else None,
        "team_id": authenticated.team_id if authenticated is not None else None,
    }


class MCPDataProtection(CustomGuardrail):
    def __init__(
        self,
        config: MCPDataProtectionConfig,
        guardrail_name: str,
        event_hook: Sequence[str] | Mode,
        default_on: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        mode: Final = (
            GuardrailEventHooks(event_hook)
            if isinstance(event_hook, str)
            else event_hook
            if isinstance(event_hook, Mode)
            else [GuardrailEventHooks(hook) for hook in event_hook]
        )
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # base initializer has untyped kwargs
            guardrail_name=guardrail_name,
            event_hook=mode,
            default_on=default_on,
            supported_event_hooks=self.get_supported_event_hooks(),
        )
        self.policy = MCPDataProtectionPolicy(config, transport)

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:  # mutable-ok: CustomGuardrail return contract
        return [GuardrailEventHooks.pre_mcp_call, GuardrailEventHooks.post_mcp_call]

    @classmethod
    def accepts_logging_only_mode(cls) -> bool:
        return False

    @staticmethod
    def get_config_model() -> type[MCPDataProtectionConfig]:
        return MCPDataProtectionConfig

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        if input_type != "request":
            return inputs
        arguments: Final = request_data.get("mcp_arguments", request_data.get("arguments"))
        finding: Final = await self.policy.inspect((arguments,))
        if finding is not None:
            raise self._rejection(finding, finding.reason)
        return inputs

    async def check_result(
        self,
        texts: tuple[str, ...],
        structured_content: object,
        request_data: Mapping[str, object],
        auth: object,
    ) -> None:
        finding: Final = await self.policy.inspect(output_values(texts, structured_content))
        if finding is None:
            return
        quarantine_id: Final = str(uuid4())
        delivered: Final = await self._request_review(
            {
                "quarantine_id": quarantine_id,
                "context": _review_context(request_data, auth),
                "reasons": [finding.reason],
                "payload": {"texts": texts, "structuredContent": structured_content},
            }
        )
        handoff: Final = "Sent for manual review." if delivered else "Manual review webhook delivery failed."
        raise self._rejection(finding, f"MCP tool output withheld. {handoff} Quarantine ID: {quarantine_id}")

    async def _request_review(self, payload: object) -> bool:
        endpoint: Final = self.policy.config.quarantine_webhook_url
        if endpoint is None:
            return False
        try:
            await self.policy.post(endpoint, payload)
        except (httpx.HTTPError, httpx.InvalidURL, asyncio.TimeoutError, ValueError):
            return False
        return True

    def _rejection(self, finding: Findings, message: str) -> GuardrailRaisedException:
        return GuardrailRaisedException(
            guardrail_name=self.guardrail_name,
            message=message,
            should_wrap_with_default_message=False,
            status_code=403,
            blocked_content=finding.blocked_content,
        )
