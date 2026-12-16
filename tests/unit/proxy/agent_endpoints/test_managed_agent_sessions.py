from dataclasses import replace
from queue import SimpleQueue
from typing import Final
from uuid import uuid4

import httpx
import pytest
import time_machine
from fastapi import HTTPException

from litellm.a2a_protocol.providers.claude_managed_agents.client import BedrockSessions, ManagedAgentError, Registration
from litellm.exceptions import BadRequestError
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import AgentCaller, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.managed_agent_sessions import managed_turn, principal_for
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.types.llms.bedrock import AwsAuthParams
from litellm.types.proxy.agent_identity import ManagedAgentContext


def test_every_caller_identity_partitions_the_principal() -> None:
    first: Final = UserAPIKeyAuth(api_key="app-key", user_id="first", team_id="team")
    assert principal_for("research", first) != principal_for("research", first.model_copy(update={"user_id": "second"}))
    assert principal_for("research", first) != principal_for("other", first)
    assert principal_for("research", first) != principal_for("research", first.model_copy(update={"team_id": "other"}))
    assert principal_for("research", first) != principal_for("research", first.model_copy(update={"api_key": "other"}))
    delegated: Final = ManagedAgentContext(agent_id="caller", user_id="first", mode="delegated")
    for key, identity in (("agent_caller", AgentCaller(user_id="first")), ("managed_agent_context", delegated)):
        alice = first.model_copy(update={key: identity})
        bob = first.model_copy(update={key: identity.model_copy(update={"user_id": "second"})})
        assert principal_for("research", alice) != principal_for("research", bob)
    token_user: Final = UserAPIKeyAuth(user_id="first", team_id="team")
    assert principal_for("research", token_user) != principal_for(
        "research", token_user.model_copy(update={"user_id": "second"})
    )
    with pytest.raises(HTTPException) as refused:
        principal_for("research", UserAPIKeyAuth(team_id="team", authenticated_by_custom_auth=True))
    assert refused.value.status_code == 403


def _dashboard_session(user_id: str) -> UserAPIKeyAuth:
    minted: Final = ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(
        LiteLLM_UserTable(user_id=user_id, user_role="internal_user", models=[], max_budget=None)
    )
    session: Final = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(minted)
    assert session is not None
    return UserAPIKeyAuth(api_key=session.token, user_id=session.user_id, team_id=session.team_id)


def test_dashboard_sessions_of_different_users_get_different_principals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", uuid4().hex)
    alice: Final = _dashboard_session("alice")
    bob: Final = _dashboard_session("bob")
    assert (alice.api_key, alice.team_id) == (bob.api_key, bob.team_id)
    assert principal_for("research", alice) != principal_for("research", bob)


async def test_encrypted_context_works_without_redis_and_rejects_foreign_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", uuid4().hex)
    registration: Final = Registration(
        agent_id="agent_research",
        custom_llm_provider="bedrock_claude_managed_agents",
        environment_id="arn:aws:bedrock:us-east-1:123456789012:project/default/anthropic-self-hosted",
        litellm_credential_name="research-bedrock",
        aws_region_name="us-east-1",
    )
    async with httpx.AsyncClient() as client:
        primary: Final = BedrockSessions(registration, AwsAuthParams(aws_role_name="role"), client)
        principal: Final = principal_for("agent-1", UserAPIKeyAuth(api_key=uuid4().hex))
        first: Final = managed_turn(principal, None, "first", primary, None)
        await first.reserve()
        context: Final = first.context_id("sesn_private")
        assert "sesn_private" not in context
        with pytest.raises(BadRequestError, match="already submitted"):
            await managed_turn(principal, None, "first", primary, None).reserve()
        with time_machine.travel("2100-01-01T00:00:00+00:00"):
            second: Final = managed_turn(principal, context, "second", primary, None)
        with pytest.raises(BadRequestError, match="in progress"):
            await second.reserve()
        await first.complete()
        await second.reserve()
        assert second.session == "sesn_private" and second.context_id("sesn_private") == context
        await second.complete()
        for invalid in (
            "sesn_private",
            context[1:],
            context[:10] + "!" + context[11:],
            encrypt_value_helper('{"v":"live_v1"}'),
        ):
            with pytest.raises(BadRequestError, match="Unknown") as caught:
                managed_turn(principal, invalid, "third", primary, None)
            assert "sesn_private" not in str(caught.value) and invalid not in str(caught.value)
        with pytest.raises(BadRequestError, match="Unknown"):
            managed_turn("other", context, "third", primary, None)
        alternate: Final = replace(primary, auth=AwsAuthParams(aws_role_name="other-role"))
        with pytest.raises(BadRequestError, match="Unknown"):
            managed_turn(principal, context, "third", alternate, None)
        sts: Final = replace(primary, auth=AwsAuthParams(aws_access_key_id="first-key"))
        changed_key: Final = replace(sts, auth=AwsAuthParams(aws_access_key_id="second-key"))
        sts_context: Final = managed_turn(principal, None, "first", sts, None).context_id("sesn_sts")
        assert "sesn_sts" not in sts_context and "first-key" not in sts_context
        with pytest.raises(BadRequestError, match="Unknown") as rotated:
            managed_turn(principal, sts_context, "third", changed_key, None)
        assert "sesn_sts" not in str(rotated.value) and "first-key" not in str(rotated.value)
        for key in ("agent_id", "environment_id", "aws_region_name", "aws_project_id", "litellm_credential_name"):
            changed = replace(primary, config=registration.model_copy(update={key: "changed"}))
            with pytest.raises(BadRequestError, match="Unknown"):
                managed_turn(principal, context, "third", changed, None)


@pytest.mark.parametrize(
    ("failure", "expected", "retryable"),
    (
        ("create", "403", True),
        ("status", "busy", True),
        ("stream", "403", True),
        (httpx.PoolTimeout, "connection", True),
        (httpx.ConnectTimeout, "connection", True),
        (httpx.ConnectError, "connection", True),
        ((400, "invalid_request_error"), "400", True),
        ((429, "rate_limit_error"), "429", True),
        ((400, "unknown"), "400", False),
        (400, "400", False),
        ((503, "rate_limit_error"), "503", False),
        (429, "429", False),
        (401, "401", True),
        (403, "403", True),
        (503, "503", False),
        (httpx.ReadError, "unknown", False),
        (httpx.ReadTimeout, "timed out", False),
        (httpx.WriteError, "unknown", False),
        (httpx.WriteTimeout, "timed out", False),
    ),
)
async def test_failed_turn_allows_retry_only_when_message_was_not_submitted(
    monkeypatch: pytest.MonkeyPatch,
    failure: str | int | tuple[int, str] | type[httpx.TransportError],
    expected: str,
    retryable: bool,
) -> None:
    from litellm.a2a_protocol.providers.claude_managed_agents.handler import run_turn

    monkeypatch.setenv("LITELLM_SALT_KEY", uuid4().hex)
    registration: Final = Registration(
        agent_id="agent_research",
        custom_llm_provider="bedrock_claude_managed_agents",
        environment_id="arn:aws:bedrock:us-east-1:123456789012:project/default/anthropic-self-hosted",
        litellm_credential_name="research-bedrock",
        aws_region_name="us-east-1",
    )

    attempts: Final = SimpleQueue[str]()

    def refuse(request: httpx.Request) -> httpx.Response:
        if failure == "create":
            assert request.method == "POST" and request.url.path.endswith("/sessions")
            return httpx.Response(403)
        if request.method == "POST":
            attempts.put(request.url.path)
            if isinstance(failure, tuple):
                status, error_type = failure
                return httpx.Response(status, json={"error": {"type": error_type, "message": "private"}})
            if failure == 400:
                accepted: Final = {"type": "user.message", "id": "input"}
                return httpx.Response(400, json={"data": [accepted], "error": {"type": "invalid_request_error"}})
            if isinstance(failure, int):
                return httpx.Response(failure)
            assert isinstance(failure, type)
            raise failure("private")
        if request.url.path.endswith("stream"):
            return httpx.Response(403 if failure == "stream" else 200, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"status": "running" if failure == "status" else "idle"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as http:
        auth: Final = AwsAuthParams(aws_access_key_id="key", aws_secret_access_key="secret", aws_session_token="token")
        client: Final = BedrockSessions(registration, auth, http)
        caller: Final = uuid4().hex
        context: Final = (
            None
            if failure == "create"
            else managed_turn(caller, None, "first", client, None).context_id("sesn_private")
        )
        failed: Final = managed_turn(caller, context, "next", client, None)
        with pytest.raises(ManagedAgentError, match=expected) as caught:
            await anext(run_turn(client, failed, "question"))
        assert "private" not in str(caught.value)
        assert attempts.qsize() == (0 if isinstance(failure, str) else 1)
        retry: Final = managed_turn(caller, context, "next", client, None)
        if not retryable:
            with pytest.raises(BadRequestError, match="already submitted"):
                await retry.reserve()
            with pytest.raises(BadRequestError, match="in progress"):
                await managed_turn(caller, context, "fresh", client, None).reserve()
            return
        await retry.reserve()
        await retry.complete()
