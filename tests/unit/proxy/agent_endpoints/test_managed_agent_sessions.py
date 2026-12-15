from dataclasses import replace
from typing import Final
from uuid import uuid4

import httpx
import pytest
import time_machine

from litellm.a2a_protocol.providers.claude_managed_agents.client import BedrockSessions, ManagedAgentError, Registration
from litellm.exceptions import BadRequestError
from litellm.proxy._types import AgentCaller, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.managed_agent_sessions import managed_turn, principal_for
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.types.llms.bedrock import AwsAuthParams
from litellm.types.proxy.agent_identity import ManagedAgentContext


def test_only_verified_custom_auth_subjects_partition_a_shared_key() -> None:
    first: Final = UserAPIKeyAuth(api_key="app-key", user_id="first", team_id="team")
    second: Final = first.model_copy(update={"user_id": "second"})
    assert principal_for("research", first) == principal_for("research", second)
    verified: Final = first.model_copy(update={"authenticated_by_custom_auth": True})
    assert principal_for("research", verified) != principal_for(
        "research", second.model_copy(update={"authenticated_by_custom_auth": True})
    )
    assert principal_for("research", first) != principal_for("other", first)
    assert principal_for("research", first) != principal_for("research", first.model_copy(update={"team_id": "other"}))
    assert principal_for("research", first) != principal_for("research", first.model_copy(update={"api_key": "other"}))
    delegated: Final = ManagedAgentContext(agent_id="caller", user_id="first", mode="delegated")
    for key, identity in (("agent_caller", AgentCaller(user_id="first")), ("managed_agent_context", delegated)):
        alice = first.model_copy(update={key: identity})
        bob = first.model_copy(update={key: identity.model_copy(update={"user_id": "second"})})
        assert principal_for("research", alice) != principal_for("research", bob)
    with pytest.raises(ManagedAgentError, match="verified caller"):
        principal_for("research", UserAPIKeyAuth(user_id="unverified"))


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


@pytest.mark.parametrize("blocked", ("create", "status", "stream"))
async def test_rejected_before_send_allows_retry_with_same_message_id(
    monkeypatch: pytest.MonkeyPatch, blocked: str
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

    def refuse(request: httpx.Request) -> httpx.Response:
        if blocked == "create":
            assert request.method == "POST" and request.url.path.endswith("/sessions")
            return httpx.Response(403)
        assert request.method == "GET"
        if request.url.path.endswith("stream"):
            return httpx.Response(403)
        return httpx.Response(200, json={"status": "running" if blocked == "status" else "idle"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as http:
        auth: Final = AwsAuthParams(aws_access_key_id="key", aws_secret_access_key="secret", aws_session_token="token")
        client: Final = BedrockSessions(registration, auth, http)
        caller: Final = uuid4().hex
        context: Final = (
            None
            if blocked == "create"
            else managed_turn(caller, None, "first", client, None).context_id("sesn_private")
        )
        failed: Final = managed_turn(caller, context, "next", client, None)
        with pytest.raises(ManagedAgentError, match=r"busy|403"):
            await anext(run_turn(client, failed, "question"))
        retry: Final = managed_turn(caller, context, "next", client, None)
        await retry.reserve()
        await retry.complete()
