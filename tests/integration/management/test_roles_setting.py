import uuid
from pathlib import Path
from typing import Final, LiteralString

import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import write_rows
from integration._support.process import OwnedState, owned_proxy
from integration._support.roles import roles_on
from integration._support.sign_in import signed_in

MINE: Final = "/management/v1/users/me/permissions"
CREATE_ROLE: Final[LiteralString] = (
    'INSERT INTO "LiteLLM_Role" (role_id, name, permissions, created_by, updated_by) '
    "VALUES ('reader', 'reader', ARRAY['guardrail.submission.read'], 'admin', 'admin')"
)
ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'


def _submit(owned: Scenario, proxy: Gateway) -> str:
    """A guardrail that another team sent for review, which ``guardrail.submission.read`` opens."""
    body: Final = {
        "guardrail_name": f"setting-{uuid.uuid4().hex[:10]}",
        "litellm_params": {
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": "https://example.com/check",
        },
    }
    response: Final = proxy.request("POST", "/guardrails/register", body, key=owned.key(team_id=owned.team()))
    assert response.status_code == 200, response.text
    guardrail_id: Final = response.json()["guardrail_id"]
    owned.cleanups.callback(proxy.request, "DELETE", f"/guardrails/{guardrail_id}")
    return f"/guardrails/submissions/{guardrail_id}"


def _answers(proxy: Gateway, key: str, submission: str) -> tuple[int, int, object]:
    return (
        proxy.request("GET", MINE, key=key).status_code,
        proxy.request("GET", submission, key=key).status_code,
        proxy.get("/get/ui_settings")["enable_custom_roles"],
    )


def _set(proxy: Gateway, value: object) -> int:
    body: Final = {"field_name": "enable_custom_roles", "field_value": value, "config_type": "general_settings"}
    return proxy.request("POST", "/config/field/update", body).status_code


def test_the_settings_api_turns_roles_on_and_off_without_a_restart(gateway: Gateway, tmp_path: Path) -> None:
    off: Final = (404, 403, False)
    with owned_proxy(gateway, tmp_path, {}, state=OwnedState.PRIVATE) as proxy, proxy.scenario() as owned:
        user_id: Final = owned.user(user_role="internal_user")
        key: Final = signed_in(proxy, owned, user_id)
        submission: Final = _submit(owned, proxy)
        write_rows(CREATE_ROLE, (), database_url=proxy.database_url)
        write_rows(ASSIGN, (user_id, "reader", "admin"), database_url=proxy.database_url)
        assert _answers(proxy, key, submission) == off

        assert _set(proxy, "yes please") == 400
        assert _answers(proxy, key, submission) == off

        assert _set(proxy, True) == 200
        eventually(lambda: _answers(proxy, key, submission), lambda found: found == (200, 200, True), seconds=60)

        assert _set(proxy, False) == 200
        eventually(lambda: _answers(proxy, key, submission), lambda found: found == off, seconds=60)


@pytest.mark.parametrize(("value", "status"), [("yes please", 404), (None, 404), (True, 200)])
def test_the_config_file_turns_roles_on_only_with_a_true_value(
    gateway: Gateway, tmp_path: Path, value: object, status: int
) -> None:
    config: Final = roles_on(tmp_path)
    loaded: Final = yaml.safe_load(config.read_text())
    general: Final = {**loaded["general_settings"], "enable_custom_roles": value}
    if value is None:
        del general["enable_custom_roles"]
    config.write_text(yaml.safe_dump({**loaded, "general_settings": general}))

    with owned_proxy(gateway, tmp_path, {}, config=config, state=OwnedState.SHARED_WITH_WORKER) as proxy:
        with proxy.scenario() as owned:
            key: Final = signed_in(proxy, owned, owned.user(user_role="internal_user"))
            assert proxy.request("GET", MINE, key=key).status_code == status
