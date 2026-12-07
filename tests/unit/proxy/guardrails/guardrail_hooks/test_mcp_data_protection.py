from typing import Final

import httpx
import pytest
from mcp.types import CallToolResult, TextContent
from pydantic import JsonValue, TypeAdapter

from litellm.exceptions import GuardrailRaisedException
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.guardrails.guardrail_hooks.mcp_data_protection.guardrail import MCPDataProtection
from litellm.proxy.guardrails.guardrail_hooks.mcp_data_protection.policy import MCPDataProtectionConfig
from litellm.proxy.mcp_server.guardrail_translation.handler import MCPGuardrailTranslationHandler
from litellm.proxy.utils import ProxyLogging
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_BODY: Final = TypeAdapter(dict[str, JsonValue])


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"url": "https://sub.allowed.example/doc"}, None),
        ({"url": "https://allowed.example.evil.example/doc"}, "Destination domain is not allowed"),
        ({"url": "https://allowed.example@evil.example/doc"}, "Destination domain is not allowed"),
        ({"destinations": [{"hostname": "blocked.allowed.example."}]}, "Destination domain is blocked"),
        ({"destinations": {"https://blocked.allowed.example/report": "primary"}}, "Destination domain is blocked"),
        ({"files": [{"file_base64": "YWJj"}]}, "Inline files are blocked"),
        ({"content": "attachment: data:text/plain,hello"}, "Inline files are blocked"),
    ],
)
async def test_pre_call_enforces_tool_arguments_but_ignores_catalog_text(
    arguments: dict[str, object], reason: str | None
) -> None:
    guardrail: Final = MCPDataProtection(
        config=MCPDataProtectionConfig(
            allowed_domains=("allowed.example",), blocked_domains=("blocked.allowed.example",), block_inline_files=True
        ),
        guardrail_name="data-protection",
        event_hook="pre_mcp_call",
    )
    data: Final[dict[str, object]] = {
        "mcp_tool_name": "upload",
        "mcp_arguments": arguments,
        "mcp_tool_description": "See https://outside.example for the upstream documentation",
    }
    handler: Final = MCPGuardrailTranslationHandler()
    if reason is None:
        assert await handler.process_input_messages(data, guardrail) is data
    else:
        with pytest.raises(GuardrailRaisedException, match=reason):
            await handler.process_input_messages(data, guardrail)


@pytest.mark.parametrize(
    ("response_status", "verdict", "fail_closed", "reason"),
    [
        (200, {"malicious": False}, True, None),
        (200, {"malicious": True}, False, "Malware scanner flagged MCP content"),
        (200, {"malicious": "false"}, True, "Malware scanner unavailable"),
        (503, {}, None, "Malware scanner unavailable"),
        (503, {}, False, None),
    ],
)
async def test_pre_call_submits_urls_and_inline_files_and_enforces_the_scanner_verdict(
    response_status: int, verdict: dict[str, object], fail_closed: bool | None, reason: str | None
) -> None:
    def scanner(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://scanner.example/check"
        assert _BODY.validate_json(request.content) == {
            "urls": ["https://files.example/report"],
            "files": [{"encoding": "base64", "data": "YWJj"}],
        }
        return httpx.Response(response_status, json=verdict)

    guardrail: Final = MCPDataProtection(
        config=MCPDataProtectionConfig.model_validate(
            {
                "scanner_api_base": "https://scanner.example/check",
                **({"scanner_fail_closed": fail_closed} if fail_closed is not None else {}),
            }
        ),
        guardrail_name="data-protection",
        event_hook="pre_mcp_call",
        transport=httpx.MockTransport(scanner),
    )
    data: Final[dict[str, object]] = {
        "mcp_tool_name": "upload",
        "mcp_arguments": {"url": "https://files.example/report", "file_base64": "YWJj"},
    }
    handler: Final = MCPGuardrailTranslationHandler()
    if reason is None:
        assert await handler.process_input_messages(data, guardrail) is data
    else:
        with pytest.raises(GuardrailRaisedException, match=reason):
            await handler.process_input_messages(data, guardrail)


@pytest.mark.parametrize(
    ("webhook_status", "handoff"),
    [(204, "Sent for manual review."), (503, "Manual review webhook delivery failed.")],
)
async def test_post_call_withholds_flagged_output_and_reports_the_review_handoff(
    monkeypatch: pytest.MonkeyPatch, webhook_status: int, handoff: str
) -> None:
    urls: Final = ["https://structured.example/report", "https://text.example/report"]
    result: Final = CallToolResult(
        content=[TextContent(type="text", text=f"Download {urls[1]}")],
        structured_content={"report": {"url": urls[0], "file_base64": "YWJj"}},
    )
    review_events: Final = []  # mutable-ok: HTTP transport records received quarantine events

    def receiver(request: httpx.Request) -> httpx.Response:
        payload: Final = _BODY.validate_json(request.content)
        if request.url.path == "/check":
            assert payload == {"urls": urls, "files": [{"encoding": "base64", "data": "YWJj"}]}
            return httpx.Response(200, json={"malicious": True})
        assert request.url == "https://review.example/quarantine"
        review_events.append(payload)
        return httpx.Response(webhook_status)

    guardrail: Final = MCPDataProtection(
        config=MCPDataProtectionConfig.model_validate(
            {
                "scanner_api_base": "https://scanner.example/check",
                "quarantine_webhook_url": "https://review.example/quarantine",
            }
        ),
        guardrail_name="data-protection",
        event_hook="post_mcp_call",
        default_on=True,
        transport=httpx.MockTransport(receiver),
    )
    monkeypatch.setattr("litellm.callbacks", [guardrail])
    auth: Final = UserAPIKeyAuth(team_id="security-team", key_alias="report-reader")
    with pytest.raises(GuardrailRaisedException, match=handoff) as blocked:
        await ProxyLogging(user_api_key_cache=UserApiKeyCache()).post_mcp_call_hook(
            response=result,
            request_data={"mcp_tool_call_metadata": {"name": "read_report", "mcp_server_name": "reports"}},
            user_api_key_dict=auth,
        )
    notice: Final = str(blocked.value)
    quarantine_id: Final = notice.split("Quarantine ID: ")[1]
    assert all(url not in notice for url in urls)
    assert review_events == [
        {
            "quarantine_id": quarantine_id,
            "context": {
                "server": "reports",
                "tool": "read_report",
                "key_alias": "report-reader",
                "key_fingerprint": None,
                "team_id": "security-team",
            },
            "reasons": ["Malware scanner flagged MCP content"],
            "payload": {"texts": [f"Download {urls[1]}"], "structuredContent": result.structured_content},
        }
    ]
