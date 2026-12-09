from hashlib import sha256
from typing import Final

import pytest
from pydantic import JsonValue

from tests.integration._support.client import Gateway, Scenario, eventually


@pytest.mark.parametrize(
    ("level", "endpoint"),
    [
        ("key", "/key/update"),
        ("user", "/user/update"),
        ("team", "/team/update"),
        ("team member", "/team/member_update"),
    ],
)
def test_ai_tool_allowlist_edits_apply_to_existing_keys(
    gateway: Gateway, scenario: Scenario, level: str, endpoint: str
) -> None:
    model: Final = scenario.model()
    user: Final = scenario.user(auto_create_key=False)
    team: Final = scenario.team()
    gateway.post("/team/member_add", {"team_id": team, "member": {"user_id": user, "role": "user"}})
    key: Final = scenario.key(user_id=user, team_id=team)
    body: Final[dict[str, JsonValue]] = {"model": model, "messages": [{"role": "user", "content": "Hello"}]}
    path: Final = "/v1/chat/completions"
    copilot: Final = {"User-Agent": "GitHubCopilotChat/0.33.0"}
    initial: Final = gateway.request("POST", path, body, key=key, headers=copilot)
    assert initial.status_code == 200, initial.text
    targets: Final[dict[str, dict[str, JsonValue]]] = {
        "key": {"key": sha256(key.encode()).hexdigest()},
        "user": {"user_id": user},
        "team": {"team_id": team},
        "team member": {"team_id": team, "user_id": user},
    }
    gateway.post(endpoint, {**targets[level], "allowed_ai_tools": ["claude-code"]})
    allowed: Final = gateway.request("POST", path, body, key=key, headers={"User-Agent": "claude-code/1.0"})
    assert allowed.status_code == 200, allowed.text
    rejected: Final = eventually(
        lambda: gateway.request("POST", path, body, key=key, headers=copilot),
        lambda response: response.status_code == 403,
        return_last_on_timeout=True,
    )
    assert rejected.status_code == 403, rejected.text
    assert f"AI tool 'copilot' is not allowed by the {level} allowlist." in rejected.text
    gateway.post(endpoint, {**targets[level], "allowed_ai_tools": []})
    restored: Final = eventually(
        lambda: gateway.request("POST", path, body, key=key, headers=copilot),
        lambda response: response.status_code == 200,
        return_last_on_timeout=True,
    )
    assert restored.status_code == 200, restored.text
