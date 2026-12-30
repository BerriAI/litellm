"""
Tests for the MCP sampling completion pipeline.

Covers building the internal `acompletion` kwargs from MCP request params
(messages, sampling options, tools, tool choice, metadata), routing the call
through the proxy router / guardrails, and the end-to-end
`handle_sampling_create_message` success and error-propagation behaviour.
"""

from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.types import CreateMessageResult, ErrorData

from litellm import Router
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.mcp_server.sampling_handler import (
    _build_completion_kwargs,
    _run_guardrails_and_call_llm,
    handle_sampling_create_message,
)


def _params(**overrides):
    base = dict(
        messages=[
            SimpleNamespace(
                role="user", content=SimpleNamespace(type="text", text="hi")
            )
        ],
        system_prompt="be concise",
        max_tokens=128,
        temperature=None,
        stop_sequences=None,
        tools=None,
        tool_choice=None,
        metadata=None,
        model_preferences=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _passthrough_add_data():
    async def _add(data, **kwargs):
        return data

    return _add


class TestBuildCompletionKwargs:
    async def test_should_include_sampling_options_and_tools(self):
        params = _params(
            temperature=0.3,
            stop_sequences=["STOP"],
            tools=[
                SimpleNamespace(
                    name="search", description="d", input_schema={"type": "object"}
                )
            ],
            tool_choice=SimpleNamespace(mode="required"),
            metadata={"trace": "abc"},
        )
        with patch(
            "litellm.proxy.litellm_pre_call_utils.add_litellm_data_to_request",
            side_effect=_passthrough_add_data(),
        ):
            kwargs = await _build_completion_kwargs(
                params=params,
                model="gpt-4o",
                user_api_key_auth=SimpleNamespace(user_id="u1"),
                raw_headers=None,
                client_ip=None,
            )

        assert kwargs["model"] == "gpt-4o"
        assert kwargs["max_tokens"] == 128
        assert kwargs["temperature"] == 0.3
        assert kwargs["stop"] == ["STOP"]
        assert kwargs["tools"][0]["function"]["name"] == "search"
        assert kwargs["tool_choice"] == "required"
        assert kwargs["metadata"]["mcp_metadata"] == {"trace": "abc"}
        assert kwargs["user"] == "u1"
        assert kwargs["messages"][0] == {"role": "system", "content": "be concise"}

    async def test_should_omit_optional_fields_when_unset(self):
        with patch(
            "litellm.proxy.litellm_pre_call_utils.add_litellm_data_to_request",
            side_effect=_passthrough_add_data(),
        ):
            kwargs = await _build_completion_kwargs(
                params=_params(),
                model="gpt-4o",
                user_api_key_auth=SimpleNamespace(user_id=None),
                raw_headers=None,
                client_ip=None,
            )

        assert "temperature" not in kwargs
        assert "stop" not in kwargs
        assert "tools" not in kwargs
        assert "tool_choice" not in kwargs
        assert kwargs["metadata"] == {}


class TestRunGuardrailsAndCallLlm:
    async def test_should_route_through_llm_router_when_available(self):
        router = MagicMock()
        router.acompletion = AsyncMock(return_value="router-response")
        with (
            patch("litellm.proxy.proxy_server.proxy_logging_obj", None),
            patch("litellm.proxy.proxy_server.llm_router", router),
        ):
            result = await _run_guardrails_and_call_llm(
                completion_kwargs={"model": "gpt-4o", "messages": []},
                user_api_key_auth=SimpleNamespace(),
            )

        assert result == "router-response"
        router.acompletion.assert_awaited_once()

    async def test_should_propagate_guardrail_rejection(self):
        plo = MagicMock()
        plo.pre_call_hook = AsyncMock(side_effect=ValueError("blocked by guardrail"))
        with patch("litellm.proxy.proxy_server.proxy_logging_obj", plo):
            with pytest.raises(ValueError, match="blocked by guardrail"):
                await _run_guardrails_and_call_llm(
                    completion_kwargs={"model": "gpt-4o", "messages": []},
                    user_api_key_auth=SimpleNamespace(),
                )


class TestHandleSamplingCreateMessagePipeline:
    async def test_should_return_message_result_on_success(self):
        auth = SimpleNamespace(user_id="u1", api_key="sk-test", token="tok")
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="the answer is 42", tool_calls=None
                    ),
                    finish_reason="stop",
                )
            ],
            model="gpt-4o",
        )
        with (
            patch(
                "litellm.proxy.mcp_server.sampling_handler._resolve_model_from_preferences",
                return_value="gpt-4o",
            ),
            patch(
                "litellm.proxy.mcp_server.sampling_handler._check_model_access",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "litellm.proxy.mcp_server.sampling_handler._run_budget_checks",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "litellm.proxy.mcp_server.sampling_handler._build_completion_kwargs",
                new_callable=AsyncMock,
                return_value={"model": "gpt-4o", "messages": []},
            ),
            patch(
                "litellm.proxy.mcp_server.sampling_handler._run_guardrails_and_call_llm",
                new_callable=AsyncMock,
                return_value=response,
            ),
        ):
            result = await handle_sampling_create_message(
                context=MagicMock(),
                params=_params(),
                default_model="gpt-4o",
                user_api_key_auth=auth,
            )

        assert isinstance(result, CreateMessageResult)
        assert result.content.text == "the answer is 42"
        assert result.stop_reason== "endTurn"

    async def test_should_reraise_known_proxy_exceptions(self):
        from litellm.exceptions import RateLimitError

        auth = SimpleNamespace(user_id="u1", api_key="sk-test", token="tok")
        with (
            patch(
                "litellm.proxy.mcp_server.sampling_handler._resolve_model_from_preferences",
                return_value="gpt-4o",
            ),
            patch(
                "litellm.proxy.mcp_server.sampling_handler._check_model_access",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "litellm.proxy.mcp_server.sampling_handler._run_budget_checks",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "litellm.proxy.mcp_server.sampling_handler._build_completion_kwargs",
                new_callable=AsyncMock,
                side_effect=RateLimitError(
                    "rate limited", llm_provider="openai", model="gpt-4o"
                ),
            ),
        ):
            with pytest.raises(RateLimitError):
                await handle_sampling_create_message(
                    context=MagicMock(),
                    params=_params(),
                    default_model="gpt-4o",
                    user_api_key_auth=auth,
                )

    async def test_should_return_error_data_on_unexpected_failure(self):
        auth = SimpleNamespace(user_id="u1", api_key="sk-test", token="tok")
        with (
            patch(
                "litellm.proxy.mcp_server.sampling_handler._resolve_model_from_preferences",
                return_value="gpt-4o",
            ),
            patch(
                "litellm.proxy.mcp_server.sampling_handler._check_model_access",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "litellm.proxy.mcp_server.sampling_handler._run_budget_checks",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "litellm.proxy.mcp_server.sampling_handler._build_completion_kwargs",
                new_callable=AsyncMock,
                side_effect=RuntimeError("kaboom"),
            ),
        ):
            result = await handle_sampling_create_message(
                context=MagicMock(),
                params=_params(),
                default_model="gpt-4o",
                user_api_key_auth=auth,
            )

        assert isinstance(result, ErrorData)
        assert "kaboom" in result.message


def _shared_and_team_b_router(*, shared_fails: bool) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "sampler",
                "litellm_params": {
                    "model": "openai/shared-model",
                    "api_key": "test",
                    "mock_response": Exception("shared deployment down") if shared_fails else "shared",
                    "order": 1,
                },
            },
            {
                "model_name": "model_name_team-b_1",
                "litellm_params": {
                    "model": "openai/team-b-model",
                    "api_key": "test",
                    "mock_response": "team-b",
                    "order": 2,
                },
                "model_info": {"team_id": "team-b", "team_public_model_name": "sampler"},
            },
        ],
        num_retries=0,
    )


def _shared_failover_and_team_b_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "sampler",
                "litellm_params": {
                    "model": "openai/shared-model",
                    "api_key": "test",
                    "mock_response": Exception("shared deployment down"),
                    "order": 1,
                },
            },
            {
                "model_name": "sampler",
                "litellm_params": {"model": "openai/shared-backup", "api_key": "test", "mock_response": "shared-backup", "order": 2},
            },
            {
                "model_name": "model_name_team-b_1",
                "litellm_params": {"model": "openai/team-b-model", "api_key": "test", "mock_response": "team-b"},
                "model_info": {"team_id": "team-b", "team_public_model_name": "sampler"},
            },
        ],
        num_retries=0,
        disable_cooldowns=True,
    )


def _teamless_auth_with_trusted_header_team() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="hashed-teamless-key").model_copy(update={"mcp_passthrough_team_id": "team-b"})


async def _sample_through_router(auth: UserAPIKeyAuth, router: Router) -> tuple[str, object]:
    kwargs: Final = await _build_completion_kwargs(
        params=_params(), model="sampler", user_api_key_auth=auth, raw_headers=None, client_ip=None
    )
    spend_team: Final = kwargs["metadata"]["user_api_key_team_id"]
    response: Final = await router.acompletion(**kwargs)
    return response.choices[0].message.content, spend_team


class TestTrustedPassthroughTeamHeaderRouting:
    async def test_header_team_labels_spend_but_never_routes_to_that_teams_deployment(self) -> None:
        auth: Final = _teamless_auth_with_trusted_header_team()
        router: Final = _shared_and_team_b_router(shared_fails=False)

        results: Final = [await _sample_through_router(auth, router) for _ in range(5)]

        assert results == [("shared", "team-b")] * 5

    async def test_header_team_deployment_stays_out_of_failover_when_shared_deployment_fails(self) -> None:
        auth: Final = _teamless_auth_with_trusted_header_team()

        with pytest.raises(Exception, match="shared deployment down"):
            await _sample_through_router(auth, _shared_and_team_b_router(shared_fails=True))

    async def test_header_team_fails_over_to_the_next_shared_order_like_a_teamless_key(self) -> None:
        router: Final = _shared_failover_and_team_b_router()
        teamless: Final = UserAPIKeyAuth(api_key="hashed-teamless-key")

        with_header: Final = [await _sample_through_router(_teamless_auth_with_trusted_header_team(), router) for _ in range(3)]
        without_header: Final = [await _sample_through_router(teamless, router) for _ in range(3)]

        assert with_header == [("shared-backup", "team-b")] * 3
        assert without_header == [("shared-backup", None)] * 3

    async def test_member_key_of_the_team_still_reaches_its_private_deployment(self) -> None:
        auth: Final = UserAPIKeyAuth(api_key="hashed-team-b-key", team_id="team-b")
        router: Final = _shared_and_team_b_router(shared_fails=False)

        results: Final = [await _sample_through_router(auth, router) for _ in range(5)]

        assert results == [("team-b", "team-b")] * 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
