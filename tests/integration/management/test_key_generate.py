from typing import Any, Dict

import pytest

from tests.integration._support.actors import TEAM_ALPHA, TEAM_BETA, Actor

pytestmark = pytest.mark.asyncio(loop_scope="session")


# (id, actor, body_extras, expected_status). Status codes pinned to observed
# handler behavior — heterogeneous (200, 400, 401) because the handler routes
# denials through three different gates (role gate, user_id mismatch, team
# member permission).
_SCENARIOS = [
    ("self/proxy_admin", Actor.PROXY_ADMIN, {}, 200),
    ("self/org_admin", Actor.ORG_ADMIN, {}, 401),
    ("self/team_admin", Actor.TEAM_ADMIN, {}, 200),
    ("self/internal_user", Actor.INTERNAL_USER, {}, 200),
    ("self/owner", Actor.OWNER, {}, 200),
    ("self/unrelated_same_org", Actor.UNRELATED_SAME_ORG, {}, 200),
    ("self/cross_org_user", Actor.CROSS_ORG_USER, {}, 200),
    ("self/service_account", Actor.SERVICE_ACCOUNT, {}, 200),
    ("team_alpha/proxy_admin", Actor.PROXY_ADMIN, {"team_id": TEAM_ALPHA}, 200),
    ("team_alpha/org_admin", Actor.ORG_ADMIN, {"team_id": TEAM_ALPHA}, 401),
    ("team_alpha/team_admin", Actor.TEAM_ADMIN, {"team_id": TEAM_ALPHA}, 200),
    ("team_alpha/internal_user", Actor.INTERNAL_USER, {"team_id": TEAM_ALPHA}, 401),
    ("team_alpha/cross_org_user", Actor.CROSS_ORG_USER, {"team_id": TEAM_ALPHA}, 400),
    ("team_beta/proxy_admin", Actor.PROXY_ADMIN, {"team_id": TEAM_BETA}, 200),
    ("team_beta/org_admin", Actor.ORG_ADMIN, {"team_id": TEAM_BETA}, 401),
    ("team_beta/team_admin", Actor.TEAM_ADMIN, {"team_id": TEAM_BETA}, 400),
    ("team_beta/internal_user", Actor.INTERNAL_USER, {"team_id": TEAM_BETA}, 400),
    ("team_beta/cross_org_user", Actor.CROSS_ORG_USER, {"team_id": TEAM_BETA}, 401),
]


@pytest.mark.parametrize(
    "actor,body_extras,expected_status",
    [(actor, body, expected) for (_id, actor, body, expected) in _SCENARIOS],
    ids=[s[0] for s in _SCENARIOS],
)
async def test_key_generate_authz_matrix(
    actor: Actor,
    body_extras: Dict[str, Any],
    expected_status: int,
    gateway_client,
    db,
    resources,
    actors,
):
    seeded = actors.keys[actor]
    body: Dict[str, Any] = {"key_alias": resources.prefix, **body_extras}

    resp = await gateway_client.post(
        "/key/generate",
        headers={"Authorization": f"Bearer {seeded.cleartext}"},
        json=body,
    )
    assert (
        resp.status_code == expected_status
    ), f"{actor.value} {body!r} → {resp.status_code}: {resp.text}"

    rows = await db.db.litellm_verificationtoken.find_many(
        where={"key_alias": resources.prefix}
    )
    if expected_status == 200:
        cleartext = resp.json()["key"]
        assert cleartext.startswith("sk-")
        assert len(rows) == 1
    else:
        assert rows == [], f"{actor.value}: denied but row leaked"


async def test_generated_key_rejects_requests_outside_its_allowlist(gateway_client, resources, actors):
    admin = actors.keys[Actor.PROXY_ADMIN]
    admin_headers = {"Authorization": f"Bearer {admin.cleartext}"}
    allowed_ips = ["192.0.2.0/24"]
    generated = await gateway_client.post(
        "/key/generate",
        headers=admin_headers,
        json={"key_alias": resources.prefix, "allowed_ips": allowed_ips},
    )
    assert generated.status_code == 200, generated.text

    key = generated.json()["key"]
    key_headers = {"Authorization": f"Bearer {key}"}
    response = await gateway_client.get("/key/info", headers=key_headers)
    assert response.status_code == 403, response.text
    cached_response = await gateway_client.get("/key/info", headers=key_headers)
    assert cached_response.status_code == 403, cached_response.text
    assert generated.json()["allowed_ips"] == allowed_ips

    updated = await gateway_client.post(
        "/key/update", headers=admin_headers, json={"key": key, "allowed_ips": ["127.0.0.0/8", "::1"]}
    )
    assert updated.status_code == 200, updated.text
    allowed = await gateway_client.get("/key/info", headers=key_headers)
    assert allowed.status_code == 200, allowed.text

    regenerated = await gateway_client.post(
        "/key/regenerate", headers=admin_headers, json={"key": key, "allowed_ips": allowed_ips}
    )
    assert regenerated.status_code == 200, regenerated.text
    assert regenerated.json()["allowed_ips"] == allowed_ips
    new_key = regenerated.json()["key"]
    new_key_headers = {"Authorization": f"Bearer {new_key}"}
    denied = await gateway_client.get("/key/info", headers=new_key_headers)
    assert denied.status_code == 403, denied.text

    invalid = await gateway_client.post(
        "/key/update", headers=admin_headers, json={"key": new_key, "allowed_ips": ["192.0.2.1/33"]}
    )
    assert invalid.status_code == 400, invalid.text

    cleared = await gateway_client.post("/key/update", headers=admin_headers, json={"key": new_key, "allowed_ips": []})
    assert cleared.status_code == 200, cleared.text
    unrestricted = await gateway_client.get("/key/info", headers=new_key_headers)
    assert unrestricted.status_code == 200, unrestricted.text
    assert unrestricted.json()["info"]["allowed_ips"] == []
