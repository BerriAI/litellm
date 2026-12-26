import contextlib
import copy
import json
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from typing import Final, Literal

import httpx
import pytest

from litellm.exceptions import GuardrailRaisedException
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.mint_security import guardrail_initializer_registry
from litellm.proxy.guardrails.guardrail_hooks.mint_security.mint_security import MintSecurityGuardrail
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import UnifiedLLMGuardrails
from litellm.types.guardrails import LitellmParams
from litellm.types.utils import Delta, GenericGuardrailAPIInputs, ModelResponseStream, StreamingChoices

GUARDRAIL_PATH: Final = "/beta/litellm_basic_guardrail_api"
TEST_KEY: Final = "-".join(("mint", "test", "key"))
SECRET: Final = "the-secret-value"
AGENT_HEADERS: Final = (
    "x-claude-code-session-id",
    "x-claude-code-agent-id",
    "x-parent-session-id",
    "x-app",
    "anthropic-client-platform",
    "anthropic-client-version",
    "originator",
    "session-id",
    "session_id",
    "thread-id",
    "conversation_id",
    "x-codex-parent-thread-id",
    "x-openai-subagent",
    "x-codex-window-id",
    "x-opencode-session-id",
    "x-session-affinity",
)


@pytest.fixture(autouse=True)
def _no_mint_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINT_GUARDRAIL_API_BASE", raising=False)
    monkeypatch.delenv("MINT_GATEWAY_KEY", raising=False)


class RecordingMint:
    def __init__(
        self,
        verdict: Mapping[str, object] | Callable[[httpx.Request], Mapping[str, object]] | None = None,
        error: Exception | None = None,
        status: int = 200,
    ) -> None:
        self.verdict: Final = verdict or {"action": "NONE"}
        self.error: Final = error
        self.status: Final = status
        self.requests: Final[list[httpx.Request]] = []

    def handler(self) -> AsyncHTTPHandler:
        return AsyncHTTPHandler(transport=httpx.MockTransport(self._respond))

    def _respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return httpx.Response(self.status, json=self.verdict(request) if callable(self.verdict) else self.verdict)


def _mint(mint: RecordingMint, **kwargs: object) -> MintSecurityGuardrail:
    return MintSecurityGuardrail(  # pyright: ignore[reportArgumentType]  # test passes a loose kwargs bag
        **{"api_key": TEST_KEY, "mint_gateway_name": "litellm-prod", "async_handler": mint.handler(), **kwargs}
    )


def _from_config(mint: RecordingMint, litellm_params: LitellmParams) -> MintSecurityGuardrail:
    guardrail: Final = guardrail_initializer_registry["mint-security"](litellm_params, {"guardrail_name": "mint-guard"})
    guardrail.async_handler = mint.handler()
    return guardrail


async def _check(
    guardrail: MintSecurityGuardrail, request_data: Mapping[str, object] | None = None
) -> GenericGuardrailAPIInputs:
    return await guardrail.apply_guardrail(
        inputs={"texts": ["hello"]},
        request_data=dict(request_data or {"metadata": {}}),
        input_type="request",
    )


def _edit(request: httpx.Request) -> Mapping[str, object]:
    sent: Final = json.loads(request.content)
    if SECRET not in json.dumps((sent["texts"], sent["tool_calls"])):
        return {"action": "NONE"}
    return {
        "action": "GUARDRAIL_INTERVENED",
        "texts": [text.replace(SECRET, "edited") for text in sent["texts"]],
        "tool_calls": [
            {
                "function": {
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"].replace(SECRET, "edited"),
                }
            }
            for call in sent["tool_calls"] or ()
        ],
    }


def _chunk(delta: Delta, finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=0, delta=delta, finish_reason=finish_reason)])


REPLY_OF_20_WORDS: Final = "".join(f"word{number} " for number in range(20))


async def _reply_of_20_words() -> AsyncGenerator[ModelResponseStream, None]:
    for number in range(20):
        yield _chunk(Delta(content=f"word{number} "))
    yield _chunk(Delta(), finish_reason="stop")


async def _text_streamed_to_the_user(mint: RecordingMint, **settings: object) -> str:
    received: Final = await _streamed_to_the_user(mint, _reply_of_20_words(), **settings)
    return "".join(chunk.choices[0].delta.content or "" for chunk in received if isinstance(chunk, ModelResponseStream))


async def _streamed_to_the_user(
    mint: RecordingMint, reply: AsyncGenerator[object, None], route: str = "/v1/chat/completions", **settings: object
) -> Sequence[object]:
    guardrail: Final = _from_config(
        mint,
        LitellmParams(  # pyright: ignore[reportArgumentType]  # test passes a loose kwargs bag
            guardrail="mint-security",
            mode="post_call",
            api_key=TEST_KEY,
            mint_gateway_name="litellm-prod",
            default_on=True,
            **settings,
        ),
    )
    received: Final[list[object]] = []
    with contextlib.suppress(GuardrailRaisedException):
        async for chunk in UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
            user_api_key_dict=UserAPIKeyAuth(request_route=route),
            response=reply,
            request_data={
                "guardrail_to_apply": guardrail,
                "stream": True,
                "litellm_metadata": {"user_api_key_request_route": route},
            },
        ):
            received.append(chunk)
    return received


async def _chat_reply(text: str, tool_arguments: str | None = None) -> AsyncGenerator[ModelResponseStream, None]:
    for word in text.split(" "):
        yield _chunk(Delta(content=f"{word} "))
    if tool_arguments is not None:
        function: Final = {"name": "Bash", "arguments": tool_arguments}
        yield _chunk(Delta(tool_calls=[{"index": 0, "id": "call_1", "type": "function", "function": function}]))
    yield _chunk(Delta(), finish_reason="stop" if tool_arguments is None else "tool_calls")


async def _anthropic_reply(text: str) -> AsyncGenerator[bytes, None]:
    message: Final = {"id": "msg_1", "type": "message", "role": "assistant", "model": "example-model", "content": []}
    for event in (
        {"type": "message_start", "message": {**message, "usage": {"input_tokens": 1, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ):
        yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


async def _checks_of_a_streamed_reply(**settings: object) -> list[str]:
    mint: Final = RecordingMint()
    await _text_streamed_to_the_user(mint, **settings)
    return ["".join(json.loads(request.content)["texts"]) for request in mint.requests]


class TestMintGuardrailUrl:
    @pytest.mark.parametrize(
        ("region", "host"),
        [
            pytest.param(None, "https://hooks.mint.security", id="default-us"),
            pytest.param("us", "https://hooks.mint.security", id="us"),
            pytest.param("eu", "https://hooks.eu.mint.security", id="eu"),
        ],
    )
    def test_region_and_gateway_build_the_callback_url(self, region: str | None, host: str) -> None:
        guardrail: Final = _mint(RecordingMint(), mint_region=region)

        assert guardrail.api_base == f"{host}/endpoint-runtime-guard/v1/gateway/litellm/litellm-prod{GUARDRAIL_PATH}"

    def test_explicit_api_base_overrides_region(self) -> None:
        guardrail: Final = _mint(RecordingMint(), api_base="https://hooks.eu.mint.security/v1/gateway/litellm/legacy")

        assert guardrail.api_base == f"https://hooks.eu.mint.security/v1/gateway/litellm/legacy{GUARDRAIL_PATH}"

    def test_environment_api_base_is_used_when_no_gateway_is_named(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MINT_GUARDRAIL_API_BASE", "https://hooks.eu.mint.security/v1/gateway/litellm/from-env")

        guardrail: Final = _mint(RecordingMint(), mint_gateway_name=None)

        assert guardrail.api_base == f"https://hooks.eu.mint.security/v1/gateway/litellm/from-env{GUARDRAIL_PATH}"

    def test_environment_api_base_wins_over_a_named_gateway(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MINT_GUARDRAIL_API_BASE", "https://hooks.eu.mint.security/v1/gateway/litellm/from-env")

        guardrail: Final = _mint(RecordingMint(), mint_region="us", mint_gateway_name="prod-us")

        assert guardrail.api_base == f"https://hooks.eu.mint.security/v1/gateway/litellm/from-env{GUARDRAIL_PATH}"

    def test_explicit_api_base_wins_over_environment_api_base(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MINT_GUARDRAIL_API_BASE", "https://hooks.eu.mint.security/v1/gateway/litellm/from-env")

        guardrail: Final = _mint(RecordingMint(), api_base="https://hooks.mint.security/v1/gateway/litellm/explicit")

        assert guardrail.api_base == f"https://hooks.mint.security/v1/gateway/litellm/explicit{GUARDRAIL_PATH}"

    def test_missing_gateway_name_raises(self) -> None:
        with pytest.raises(ValueError, match="mint_gateway_name"):
            _mint(RecordingMint(), mint_region="eu", mint_gateway_name=None)

    def test_missing_access_key_raises(self) -> None:
        with pytest.raises(ValueError, match="MINT_GATEWAY_KEY"):
            _mint(RecordingMint(), api_key=None)

    @pytest.mark.parametrize(
        "gateway_name",
        [
            pytest.param("-leading-hyphen", id="leading-hyphen"),
            pytest.param("has/slash", id="path-separator"),
            pytest.param("a" * 64, id="too-long"),
        ],
    )
    def test_invalid_gateway_name_raises(self, gateway_name: str) -> None:
        with pytest.raises(ValueError, match="mint_gateway_name"):
            _mint(RecordingMint(), mint_gateway_name=gateway_name)


class TestMintGuardrailCallback:
    @pytest.mark.asyncio
    async def test_access_key_from_environment_is_sent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MINT_GATEWAY_KEY", TEST_KEY)
        mint: Final = RecordingMint()

        await _check(_mint(mint, api_key=None))

        assert mint.requests[0].headers["x-api-key"] == TEST_KEY

    @pytest.mark.asyncio
    @pytest.mark.parametrize("header", AGENT_HEADERS)
    async def test_agent_header_value_reaches_mint(self, header: str) -> None:
        mint: Final = RecordingMint()
        value: Final = f"value-of-{header}"

        await _check(_mint(mint), {"proxy_server_request": {"headers": {header: value}}})

        assert _forwarded_headers(mint)[header] == value

    @pytest.mark.asyncio
    async def test_codex_turn_metadata_and_unlisted_headers_stay_masked(self) -> None:
        mint: Final = RecordingMint()
        headers: Final = {
            "x-codex-turn-metadata": '{"workspaces":{"/repo":{"associated_remote_urls":["https://t@example.test/r"]}}}',
            "x-unlisted": "value",
        }

        await _check(_mint(mint), {"proxy_server_request": {"headers": headers}})

        forwarded: Final = _forwarded_headers(mint)
        assert forwarded["x-codex-turn-metadata"] != headers["x-codex-turn-metadata"]
        assert forwarded["x-unlisted"] != "value"

    @pytest.mark.asyncio
    async def test_configured_extra_headers_are_added_to_mint_defaults(self) -> None:
        mint: Final = RecordingMint()
        headers: Final = {"x-team": "payments", "x-opencode-session-id": "session-2"}

        await _check(_mint(mint, extra_headers=["X-Team"]), {"proxy_server_request": {"headers": headers}})

        forwarded: Final = _forwarded_headers(mint)
        assert forwarded["x-team"] == "payments"
        assert forwarded["x-opencode-session-id"] == "session-2"

    @pytest.mark.asyncio
    async def test_block_is_reported_under_the_configured_guardrail_name(self) -> None:
        mint: Final = RecordingMint(verdict={"action": "BLOCKED", "blocked_reason": "secret in prompt"})

        with pytest.raises(GuardrailRaisedException) as raised:
            await _check(_mint(mint, guardrail_name="mint-prod"))

        assert raised.value.guardrail_name == "mint-prod"


def _forwarded_headers(mint: RecordingMint) -> Mapping[str, str]:
    return json.loads(mint.requests[0].content)["request_headers"]


class TestMintGuardrailInitializer:
    def test_initializer_builds_regional_url(self) -> None:
        litellm_params: Final = LitellmParams(
            guardrail="mint-security",
            mode="pre_call",
            api_key=TEST_KEY,
            mint_region="eu",
            mint_gateway_name="litellm-prod",
        )

        guardrail: Final = _from_config(RecordingMint(), litellm_params)

        assert (
            guardrail.api_base
            == f"https://hooks.eu.mint.security/endpoint-runtime-guard/v1/gateway/litellm/litellm-prod{GUARDRAIL_PATH}"
        )

    def test_unset_timeout_defaults_to_seconds_not_minutes(self) -> None:
        litellm_params: Final = LitellmParams(
            guardrail="mint-security", mode="pre_call", api_key=TEST_KEY, mint_gateway_name="litellm-prod"
        )

        guardrail: Final = _from_config(RecordingMint(), litellm_params)

        assert guardrail.timeout is not None and guardrail.timeout <= 10

    def test_configured_retries_and_streaming_options_are_kept(self) -> None:
        litellm_params: Final = LitellmParams(
            guardrail="mint-security",
            mode="post_call",
            api_key=TEST_KEY,
            mint_gateway_name="litellm-prod",
            num_retries=2,
            streaming_end_of_stream_only=True,
        )

        guardrail: Final = _from_config(RecordingMint(), litellm_params)

        assert guardrail.num_retries == 2
        assert guardrail.streaming_end_of_stream_only is True


UNREACHABLE: Final = (
    pytest.param({"error": httpx.ConnectError("connection refused")}, id="refused"),
    pytest.param({"error": httpx.ReadTimeout("slow")}, id="timeout"),
    pytest.param({"status": 503}, id="unavailable"),
)
OTHER_ERRORS: Final = (
    pytest.param({"status": 401}, id="rejected-key"),
    pytest.param({"status": 403}, id="forbidden"),
    pytest.param({"status": 413}, id="too-large"),
    pytest.param({"status": 500}, id="server-error"),
    pytest.param({"verdict": lambda _: {}}, id="empty-answer"),
    pytest.param({"verdict": {"action": "SOMETHING_NEW"}}, id="unknown-action"),
)


def _params(**settings: object) -> LitellmParams:
    return LitellmParams(  # pyright: ignore[reportArgumentType]  # test passes a loose kwargs bag
        guardrail="mint-security", mode="pre_call", api_key=TEST_KEY, mint_gateway_name="litellm-prod", **settings
    )


async def _is_let_through(failure: Mapping[str, object], litellm_params: LitellmParams) -> bool:
    mint: Final = RecordingMint(**failure)  # pyright: ignore[reportArgumentType]  # test passes a loose kwargs bag
    guardrail: Final = _from_config(mint, litellm_params)
    try:
        return (await _check(guardrail))["texts"] == ["hello"]
    except Exception:
        assert mint.requests
        return False


class TestMintGuardrailFailure:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", [*UNREACHABLE, *OTHER_ERRORS])
    async def test_call_is_blocked_by_default(self, failure: Mapping[str, object]) -> None:
        assert not await _is_let_through(failure, _params())

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [401, 503])
    async def test_guardrail_built_without_a_config_blocks_too(self, status: int) -> None:
        with pytest.raises(Exception, match=str(status)):
            await _check(_mint(RecordingMint(status=status)))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", UNREACHABLE)
    async def test_fail_open_lets_the_call_through_when_mint_is_unreachable(
        self, failure: Mapping[str, object]
    ) -> None:
        assert await _is_let_through(failure, _params(unreachable_fallback="fail_open"))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", OTHER_ERRORS)
    async def test_fail_open_still_blocks_other_errors(self, failure: Mapping[str, object]) -> None:
        assert not await _is_let_through(failure, _params(unreachable_fallback="fail_open"))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", [*UNREACHABLE, *OTHER_ERRORS])
    async def test_fail_on_error_false_lets_every_failed_check_through(self, failure: Mapping[str, object]) -> None:
        assert await _is_let_through(failure, _params(fail_on_error=False))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("settings", "let_through"),
        [
            pytest.param({}, False, id="default"),
            pytest.param({"unreachable_fallback": "fail_open"}, True, id="fail-open"),
        ],
    )
    async def test_guardrail_saved_through_the_api_keeps_its_choice(
        self, settings: Mapping[str, object], let_through: bool
    ) -> None:
        reloaded: Final = LitellmParams(**_params(**settings).model_dump())

        assert await _is_let_through({"error": httpx.ConnectError("down")}, reloaded) is let_through


class TestMintGuardrailStreaming:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("settings", [{}, {"streaming_transform_mode": "incremental_diff"}])
    async def test_streamed_reply_is_checked_once_in_full(self, settings: Mapping[str, object]) -> None:
        assert await _checks_of_a_streamed_reply(**settings) == [REPLY_OF_20_WORDS]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "settings",
        [
            {"streaming_end_of_stream_only": False},
            {"streaming_sampling_rate": 10},
        ],
    )
    async def test_asking_for_checks_during_the_reply_is_respected(self, settings: Mapping[str, object]) -> None:
        assert len(await _checks_of_a_streamed_reply(**settings)) > 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("settings", [{}, {"streaming_end_of_stream_only": True}])
    async def test_blocked_streamed_reply_never_reaches_the_user(self, settings: Mapping[str, object]) -> None:
        mint: Final = RecordingMint({"action": "BLOCKED", "blocked_reason": "secret in reply"})

        assert await _text_streamed_to_the_user(mint, **settings) == ""
        assert len(mint.requests) == 1

    @pytest.mark.asyncio
    async def test_allowed_streamed_reply_reaches_the_user_unchanged(self) -> None:
        assert await _text_streamed_to_the_user(RecordingMint()) == REPLY_OF_20_WORDS

    @pytest.mark.asyncio
    async def test_hold_can_be_turned_off_to_keep_live_streaming(self) -> None:
        mint: Final = RecordingMint({"action": "BLOCKED", "blocked_reason": "secret in reply"})

        assert await _text_streamed_to_the_user(mint, streaming_buffer_until_moderated=False) == REPLY_OF_20_WORDS
        assert len(mint.requests) == 1

    @pytest.mark.asyncio
    async def test_blocked_tool_call_never_reaches_the_agent_when_text_streams_live(self) -> None:
        received: Final = await _streamed_to_the_user(
            RecordingMint({"action": "BLOCKED", "blocked_reason": "secret in tool call"}),
            _chat_reply("deploying now", f"--key {SECRET}"),
            streaming_buffer_until_moderated=False,
        )

        assert not [c for c in received if isinstance(c, ModelResponseStream) and c.choices[0].delta.tool_calls]


class TestMintGuardrailEditedAnswer:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("route", "reply"),
        [
            pytest.param("/v1/chat/completions", lambda: _chat_reply(f"it is {SECRET} ok"), id="chat-text"),
            pytest.param("/v1/chat/completions", lambda: _chat_reply("deploying", f"--key {SECRET}"), id="chat-tool"),
            pytest.param("/v1/messages", lambda: _anthropic_reply(f"it is {SECRET} ok"), id="anthropic-text"),
        ],
    )
    async def test_streamed_reply_never_reaches_the_user(
        self, route: str, reply: Callable[[], AsyncGenerator[object, None]]
    ) -> None:
        mint: Final = RecordingMint(_edit)

        assert await _streamed_to_the_user(mint, reply(), route) == []
        assert len(mint.requests) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("input_type", ["request", "response"])
    async def test_call_is_blocked_under_the_configured_guardrail_name(
        self, input_type: Literal["request", "response"]
    ) -> None:
        with pytest.raises(GuardrailRaisedException, match="edited") as raised:
            await _mint(RecordingMint(_edit), guardrail_name="mint-prod").apply_guardrail(
                inputs={"texts": [f"it is {SECRET}"]}, request_data={"metadata": {}}, input_type=input_type
            )

        assert raised.value.guardrail_name == "mint-prod"
        assert raised.value.blocked_content is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "answer",
        [
            pytest.param({"action": "GUARDRAIL_INTERVENED"}, id="no-new-text"),
            pytest.param({"action": "NONE", "texts": ["edited"]}, id="texts"),
            pytest.param({"action": "NONE", "images": ["https://example.test/edited.png"]}, id="images"),
            pytest.param({"action": "NONE", "tools": [{"type": "function", "function": {"name": "x"}}]}, id="tools"),
            pytest.param(
                {"action": "NONE", "structured_messages": [{"role": "user", "content": "edited"}]}, id="messages"
            ),
        ],
    )
    @pytest.mark.parametrize("settings", [{}, {"fail_on_error": False}])
    async def test_every_kind_of_edit_is_blocked(
        self, answer: Mapping[str, object], settings: Mapping[str, object]
    ) -> None:
        with pytest.raises(GuardrailRaisedException, match="edited"):
            await _mint(RecordingMint(answer), **settings).apply_guardrail(
                inputs={"texts": ["hello"], "structured_messages": [{"role": "user", "content": "hello"}]},
                request_data={"metadata": {}},
                input_type="request",
            )

    @pytest.mark.asyncio
    async def test_an_allowed_call_that_mint_repeats_back_is_not_an_edit(self) -> None:
        def repeat(request: httpx.Request) -> Mapping[str, object]:
            sent: Final = json.loads(request.content)
            return {"action": "NONE", **{key: sent[key] for key in ("texts", "tools", "structured_messages")}}

        checked: Final = await _mint(RecordingMint(repeat)).apply_guardrail(
            inputs={
                "texts": ["hello"],
                "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
                "structured_messages": [{"role": "user", "content": "hello"}],
            },
            request_data={"metadata": {}},
            input_type="request",
        )

        assert checked["texts"] == ["hello"]


def _custom_call(tool_input: str) -> Mapping[str, object]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call-1", "type": "custom", "custom": {"name": "patch", "input": tool_input}}],
    }


def _legacy_call(arguments: str) -> Mapping[str, object]:
    return {"role": "assistant", "content": None, "function_call": {"name": "save", "arguments": arguments}}


def _tool_result(content: str) -> Mapping[str, object]:
    return {"role": "tool", "tool_call_id": "call-1", "content": content}


def _legacy_result(content: str) -> Mapping[str, object]:
    return {"role": "function", "name": "save", "content": content}


def _block_secret(request: httpx.Request) -> Mapping[str, object]:
    sent: Final = json.loads(request.content)
    arguments: Final = [call["function"]["arguments"] for call in sent["tool_calls"] or ()]
    return {"action": "BLOCKED"} if SECRET in json.dumps((sent["texts"], arguments)) else {"action": "NONE"}


async def _send_chat(mint: RecordingMint, *history: Mapping[str, object], **settings: object) -> Mapping[str, object]:
    data: Final = {"model": "gpt", "messages": [{"role": "user", "content": "hi"}, *copy.deepcopy(history)]}
    return await OpenAIChatCompletionsHandler().process_input_messages(
        data=data, guardrail_to_apply=_from_config(mint, _params(**settings))
    )


class TestChatHistoryToolCalls:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "history",
        [
            pytest.param((_custom_call(SECRET), _tool_result("ok")), id="custom-tool-input"),
            pytest.param((_custom_call("x"), _tool_result(SECRET)), id="custom-tool-result"),
            pytest.param((_legacy_call(SECRET), _legacy_result("ok")), id="legacy-function-arguments"),
            pytest.param((_legacy_call("{}"), _legacy_result(SECRET)), id="legacy-function-result"),
        ],
    )
    async def test_secret_in_the_history_is_blocked(self, history: Sequence[Mapping[str, object]]) -> None:
        with pytest.raises(GuardrailRaisedException):
            await _send_chat(RecordingMint(_block_secret), *history)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mint", "settings"),
        [
            pytest.param(RecordingMint(_block_secret), {}, id="allowed"),
            pytest.param(RecordingMint(status=503), {"unreachable_fallback": "fail_open"}, id="fail-open"),
        ],
    )
    async def test_history_reaches_the_model_unchanged(
        self, mint: RecordingMint, settings: Mapping[str, object]
    ) -> None:
        history: Final = (_custom_call("x"), _tool_result("ok"), _legacy_call("{}"), _legacy_result("ok"))

        sent_on: Final = await _send_chat(mint, *history, **settings)

        assert mint.requests
        assert sent_on["messages"] == [{"role": "user", "content": "hi"}, *history]


class TestWhatMintReceives:
    @pytest.mark.asyncio
    async def test_images_files_and_original_messages_stay_in_the_proxy(self) -> None:
        mint: Final = RecordingMint()
        image: Final = "data:image/png;base64,aW1hZ2U="
        attached: Final = "data:application/pdf;base64,ZmlsZQ=="
        content: Final = [
            {"type": "text", "text": "read these"},
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "file", "file": {"filename": "a.pdf", "file_data": attached}},
        ]

        sent_on: Final = await _send_chat(mint, {"role": "user", "content": content})

        body: Final = mint.requests[0].content.decode()
        assert json.loads(body)["texts"] == ["hi", "read these"]
        assert image not in body
        assert attached not in body
        assert sent_on["messages"][1]["content"] == content

    @pytest.mark.asyncio
    async def test_tool_definitions_reach_mint(self) -> None:
        mint: Final = RecordingMint()
        tools: Final = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]

        await _mint(mint).apply_guardrail(
            inputs={"texts": ["hello"], "tools": tools}, request_data={"metadata": {}}, input_type="request"
        )

        assert json.loads(mint.requests[0].content)["tools"] == tools
