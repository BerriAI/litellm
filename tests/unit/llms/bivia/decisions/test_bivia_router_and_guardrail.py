import asyncio
import json

import httpx
import pytest


def test_bivia_complexity_router_classifier_config_and_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.router_strategy.complexity_router.config import (
        OpenSourceClassifierConfig,
        OpenSourceClassifierConnection,
        resolve_open_source_classifier_connection,
    )
    from litellm.router_strategy.complexity_router.jev_classifier import (
        HttpJevClassifierClient,
        JevSystemOneResponse,
        JevUsage,
        jev_classifier_cost,
    )

    monkeypatch.setenv("A8_API_KEY", "a8-router-key")
    monkeypatch.delenv("BIVIA_API_KEY", raising=False)
    monkeypatch.delenv("BIVIA_API_BASE", raising=False)

    cfg = OpenSourceClassifierConfig(provider="bivia")
    assert cfg.model == "dec-1"

    conn = resolve_open_source_classifier_connection(cfg)
    assert conn == OpenSourceClassifierConnection(
        provider="bivia",
        api_base="https://api.articul8.ai/bivia",
        api_key="a8-router-key",
    )

    client_with_v1 = HttpJevClassifierClient(
        api_base="https://api.articul8.ai/bivia/v1/",
        api_key="a8-router-key",
        http_client=httpx.AsyncClient(),
        provider="bivia",
    )
    assert client_with_v1._request_url("dec-1") == "https://api.articul8.ai/bivia/v1/systemone"

    import litellm

    expected_rate = float(litellm.model_cost["bivia/dec-1"]["input_cost_per_token"])
    usage = JevUsage(input_tokens=48, output_tokens=0, billable_tokens=1000)
    resp = JevSystemOneResponse(model="dec-1", answers={}, usage=usage)
    assert jev_classifier_cost(response=resp, configured_model="dec-1", provider="bivia") == pytest.approx(
        1000 * expected_rate
    )


def test_bivia_compaction_guardrail_defaults_and_v1_base_stripping(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.guardrails.auto_router_compression import COMPRESSION_GUARDRAIL_PROVIDERS
    from litellm.proxy.guardrails.guardrail_hooks.bivia.bivia import BiviaGuardrail
    from litellm.types.guardrails import SupportedGuardrailIntegrations

    monkeypatch.setenv("A8_API_KEY", "a8-guardrail-key")
    monkeypatch.delenv("BIVIA_API_KEY", raising=False)
    monkeypatch.delenv("BIVIA_API_BASE", raising=False)

    guardrail = BiviaGuardrail(
        guardrail_name="bivia-compaction",
        api_base="https://api.articul8.ai/bivia/v1/",
    )
    assert guardrail.typesafe_api_base == "https://api.articul8.ai/bivia"
    assert guardrail.jev_model == "dec-1"
    assert guardrail._provider_id == "bivia"
    assert guardrail._provider_label == "Bivia"
    assert "Bivia compaction" in guardrail._dropped_result_text
    assert guardrail._serialize_state_as_json_string is True
    assert SupportedGuardrailIntegrations.BIVIA.value == "bivia"
    assert "bivia" in COMPRESSION_GUARDRAIL_PROVIDERS


def test_bivia_compaction_guardrail_apply_guardrail_compacts_irrelevant_exchange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.bivia.bivia import BIVIA_DROPPED_RESULT_TEXT, BiviaGuardrail

    monkeypatch.setenv("A8_API_KEY", "a8-guardrail-key")
    captured_calls: list[dict[str, object]] = []

    class _FakeAsyncHandler:
        async def post(self, **kwargs: object) -> httpx.Response:
            captured_calls.append(kwargs)
            return httpx.Response(
                status_code=200,
                content=json.dumps(
                    {
                        "model": "dec-1",
                        "answers": {"e0": {"type": "noul", "noul": 0.12}},
                        "usage": {"input_tokens": 120, "output_tokens": 0, "billable_tokens": 1000},
                    }
                ).encode(),
                request=httpx.Request("POST", str(kwargs["url"])),
            )

    guardrail = BiviaGuardrail(
        guardrail_name="bivia-compaction",
        min_chars_to_evaluate=10,
        async_handler=_FakeAsyncHandler(),  # type: ignore[arg-type]
    )

    messages = [
        {"role": "user", "content": "Check my billing status."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Unrelated stale output " * 20},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "get_invoice", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": "Latest invoice #991 is paid."},
        {"role": "user", "content": "Now summarize my latest invoice."},
    ]
    request_data: dict[str, object] = {}

    result = asyncio.run(
        guardrail.apply_guardrail(
            inputs={"structured_messages": messages},  # type: ignore[typeddict-item]
            request_data=request_data,
            input_type="request",
        )
    )

    assert len(captured_calls) == 1
    assert captured_calls[0]["url"] == "https://api.articul8.ai/bivia/v1/systemone"
    sent_json = captured_calls[0]["json"]
    assert isinstance(sent_json, dict)
    assert isinstance(sent_json["state"], str)
    assert json.loads(sent_json["state"])["task"] == "Now summarize my latest invoice."

    compacted = result.get("structured_messages")
    assert isinstance(compacted, list)
    assert compacted[2]["content"] == BIVIA_DROPPED_RESULT_TEXT

    metadata = request_data.get("metadata")
    assert isinstance(metadata, dict)
    guardrail_info = metadata.get("standard_logging_guardrail_information")
    assert isinstance(guardrail_info, list) and len(guardrail_info) == 1
    assert guardrail_info[0]["guardrail_provider"] == "bivia"
    assert guardrail_info[0]["guardrail_status"] == "success"
