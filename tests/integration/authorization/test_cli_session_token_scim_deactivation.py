import uuid
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.database import read_rows
from integration._support.process import proxy_salt_key
from pydantic import JsonValue

from litellm.proxy._types import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

SCIM_HEADERS: Final = {"Content-Type": "application/scim+json"}
SCIM_PATCH_OP_SCHEMA: Final = "urn:ietf:params:scim:api:messages:2.0:PatchOp"


def _set_scim_active(gateway: Gateway, user_id: str, active: bool, *, key: str | None = None) -> int:
    body: Final[dict[str, JsonValue]] = {
        "schemas": [SCIM_PATCH_OP_SCHEMA],
        "Operations": [{"op": "replace", "path": "active", "value": active}],
    }
    return gateway.request("PATCH", f"/scim/v2/Users/{user_id}", body, key=key, headers=SCIM_HEADERS).status_code


@pytest.mark.parametrize("user_role", ["proxy_admin", "internal_user"])
def test_a_scim_deactivated_users_cli_session_token_is_refused(
    gateway: Gateway, monkeypatch: pytest.MonkeyPatch, user_role: str
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", proxy_salt_key())
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        user_id: Final = scenario.user(user_role=user_role)
        team_id: Final = scenario.team(models=[model], members_with_roles=[{"role": "user", "user_id": user_id}])
        token: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
            user_info=LiteLLM_UserTable(user_id=user_id, user_role=user_role, teams=[team_id], models=[]),
            team_id=team_id,
        )
        chat: Final[dict[str, JsonValue]] = {
            "model": model,
            "messages": [{"role": "user", "content": f"scim deactivation {uuid.uuid4().hex}"}],
        }
        before: Final = gateway.request("POST", "/v1/chat/completions", chat, key=token)
        assert before.status_code == 200, before.text

        assert _set_scim_active(gateway, user_id, False) == 200

        after: Final = gateway.request("POST", "/v1/chat/completions", chat, key=token)
        assert after.status_code == 401, after.text
        assert "deactivated via SCIM" in after.text
        assert _set_scim_active(gateway, user_id, True, key=token) == 401
        assert read_rows(
            """SELECT metadata->>'scim_active' AS active FROM "LiteLLM_UserTable" WHERE user_id = %s""", (user_id,)
        ) == [{"active": "false"}]
