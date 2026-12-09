import httpx
import jwt
import pytest

from litellm.integrations.lens.proxy.prompt_runtime import apply_lens_prompt
from litellm.integrations.lens.remote import LensConnection
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth


@pytest.mark.asyncio
async def test_managed_chat_applies_next_production_revision_for_the_authenticated_team(monkeypatch):
    secret = "x" * 32
    monkeypatch.setenv("LENS_GATEWAY_SECRET", secret)
    monkeypatch.setenv("LITELLM_LENS_URL", "https://lens.example.test")
    monkeypatch.setenv("LITELLM_LENS_SERVICE_TOKEN", "y" * 32)
    selected = 1

    def lens(request):
        claims = jwt.decode(
            request.headers["authorization"].split()[1],
            secret,
            algorithms=["HS256"],
            options={"verify_aud": False},
        )
        assert claims["identity"]["team_id"] == "payments-team"
        assert dict(request.url.params) == {"name": "card-delivery"}
        return httpx.Response(
            200,
            json={
                "id": "config",
                "agent": "card-delivery",
                "version": selected,
                "author": "developer",
                "message": "Synthetic rehearsal",
                "created_at": "2026-01-01T00:00:00Z",
                "config": {
                    "model": f"approved-{selected}",
                    "params": {"max_tokens": 40 * selected},
                    "prompts": {"system": {"template": "{{tier}} status", "variables": {"tier": {"type": "str"}}}},
                },
            },
        )

    data = {
        "model": "unused",
        "messages": [{"role": "user", "content": "Dispatched"}],
        "metadata": {"lens_prompt": "card-delivery", "lens_prompt_variables": {"tier": "gold"}, "tag": "demo"},
    }
    auth = UserAPIKeyAuth(user_id="developer", team_id="payments-team", user_role=LitellmUserRoles.INTERNAL_USER)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lens)) as client:
        monkeypatch.setattr(LensConnection, "control_client", lambda _: client)
        first = await apply_lens_prompt("/v1/chat/completions", data, auth)
        selected = 2
        second = await apply_lens_prompt("/v1/chat/completions", data, auth)
        selected = 1
        rolled_back = await apply_lens_prompt("/v1/chat/completions", data, auth)
    assert (
        first
        == rolled_back
        == {
            "model": "approved-1",
            "max_tokens": 40,
            "messages": [{"role": "system", "content": "gold status"}, {"role": "user", "content": "Dispatched"}],
            "metadata": {"lens.config.id": "config", "lens.config.version": 1, "tag": "demo"},
        }
    )
    assert second == {
        **first,
        "model": "approved-2",
        "max_tokens": 80,
        "metadata": {"lens.config.id": "config", "lens.config.version": 2, "tag": "demo"},
    }
