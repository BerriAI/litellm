import uuid
from hashlib import sha256
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml

from tests.integration._support.client import Gateway, Scenario, eventually, list_value, object_value, string_value
from tests.integration._support.daily_activity import DAY, USER_SPEND, DailyRow, delete_daily_rows, insert_daily_rows
from tests.integration._support.database import read_rows
from tests.integration._support.process import owned_proxy


def _denied_by_scope(response: httpx.Response) -> bool:
    return response.status_code == 403 and "personal key" in response.text


def _daily_row(user_id: str, spend: float) -> DailyRow:
    return DailyRow(
        table=USER_SPEND,
        entity_column="user_id",
        entity=user_id,
        api_key=f"integration-scope-{uuid.uuid4().hex}",
        date=DAY,
        model="scope-model",
        provider="openai",
        prompt_tokens=1,
        completion_tokens=1,
        spend=spend,
        successful_requests=1,
        failed_requests=0,
    )


@pytest.mark.parametrize(
    ("method", "path"),
    (
        ("POST", "/key/generate"),
        ("POST", "/v2/key/info"),
        ("GET", "/key/list"),
        ("GET", "/user/list"),
        ("GET", "/user/info"),
        ("GET", "/team/list"),
        ("GET", "/spend/logs"),
        ("GET", "/user/daily/activity/aggregated"),
        ("GET", "/v1/files"),
        ("POST", "/v1/batches"),
        ("POST", "/guardrails/apply_guardrail"),
        ("GET", "/v1/mcp/server"),
        ("POST", "/mcp/"),
        ("POST", "/vertex_ai/v1/projects/p/locations/l/publishers/google/models/m:generateContent"),
        ("POST", "/model/new"),
    ),
)
def test_personal_key_is_refused_every_route_outside_models_and_self_reads(
    gateway: Gateway, method: str, path: str
) -> None:
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role="proxy_admin")
        personal: Final = scenario.key(user_id=owner, allowed_scope="personal")
        response: Final = gateway.request(method, path, {} if method == "POST" else None, key=personal)
        assert _denied_by_scope(response), f"{method} {path}: {response.status_code} {response.text}"


def test_personal_key_calls_and_lists_models_and_spend_stays_with_its_owner(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        owner: Final = scenario.user(user_role="internal_user")
        personal: Final = scenario.key(user_id=owner, models=[model], allowed_scope="personal")
        hashed: Final = sha256(personal.encode()).hexdigest()

        completion: Final = gateway.chat(model, key=personal)
        listed: Final = gateway.request("GET", "/v1/models", key=personal)
        assert listed.status_code == 200, listed.text
        assert [object_value(entry)["id"] for entry in list_value(object_value(listed.json())["data"])] == [model]
        retrieved: Final = gateway.request("GET", f"/v1/models/{model}", key=personal)
        assert retrieved.status_code == 200, retrieved.text
        rows: Final = eventually(
            lambda: read_rows(
                'SELECT "user", api_key FROM "LiteLLM_SpendLogs" WHERE request_id=%s', (string_value(completion["id"]),)
            ),
            lambda values: len(values) == 1,
            seconds=70,
        )
        assert rows == [{"user": owner, "api_key": hashed}]


def test_personal_scope_leaves_a_viewers_model_access_as_it_was(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        viewer: Final = scenario.user(user_role="proxy_admin_viewer")
        body: Final = {"model": model, "messages": [{"role": "user", "content": "viewer control"}]}
        statuses: Final = {
            scope: gateway.request(
                "POST",
                "/v1/chat/completions",
                body,
                key=scenario.key(user_id=viewer, models=[model], allowed_scope=scope),
            ).status_code
            for scope in (None, "personal")
        }
        assert statuses == {None: 200, "personal": 200}


@pytest.mark.parametrize("alias", ("/openai/deployments/{model}", "/engines/{model}"))
def test_personal_key_calls_models_through_the_deployment_and_engine_aliases(gateway: Gateway, alias: str) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        owner: Final = scenario.user(user_role="internal_user")
        uncapped: Final = scenario.key(user_id=owner, models=[model])
        personal: Final = scenario.key(user_id=owner, models=[model], allowed_scope="personal")
        prefix: Final = alias.format(model=model)
        chat_body: Final = {"model": model, "messages": [{"role": "user", "content": "alias control"}]}
        embedding_body: Final = {"model": model, "input": "alias control"}

        chat: Final = gateway.request("POST", f"{prefix}/chat/completions", chat_body, key=personal)
        assert chat.status_code == 200, chat.text
        embeddings: Final = {
            name: gateway.request("POST", f"{prefix}/embeddings", embedding_body, key=key)
            for name, key in (("uncapped", uncapped), ("personal", personal))
        }
        assert embeddings["personal"].status_code == embeddings["uncapped"].status_code, embeddings["personal"].text
        assert not _denied_by_scope(embeddings["personal"]), embeddings["personal"].text
        assert _denied_by_scope(gateway.request("POST", "/v1/rerank", {"model": model}, key=personal))


def test_personal_key_of_an_admin_lists_only_the_models_it_can_call(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        callable_model: Final = scenario.model()
        other_model: Final = scenario.model()
        admin: Final = scenario.user(user_role="proxy_admin")
        keys: Final = {
            "unscoped": scenario.key(user_id=admin, models=[callable_model]),
            "personal": scenario.key(user_id=admin, models=[callable_model], allowed_scope="personal"),
        }

        listings: Final = {
            name: gateway.request("GET", "/v1/models", params={"scope": "expand"}, key=key)
            for name, key in keys.items()
        }
        assert {name: response.status_code for name, response in listings.items()} == {
            "unscoped": 200,
            "personal": 200,
        }, {name: response.text for name, response in listings.items()}
        listed: Final = {
            name: {model["id"] for model in response.json()["data"]} for name, response in listings.items()
        }
        assert listed["personal"] == {callable_model}
        assert {callable_model, other_model} <= listed["unscoped"]


@pytest.mark.parametrize(
    ("route", "name_field"),
    [("/model/info", "model_name"), ("/v1/model/info", "model_name"), ("/model_group/info", "model_group")],
)
def test_personal_key_reads_model_info_as_an_internal_user_would(gateway: Gateway, route: str, name_field: str) -> None:
    with gateway.scenario() as scenario:
        callable_model: Final = scenario.model()
        other_model: Final = scenario.model()
        admin: Final = scenario.user(user_role="proxy_admin")
        keys: Final = {
            "internal_user": scenario.key(user_id=scenario.user(user_role="internal_user"), models=[callable_model]),
            "admin_personal": scenario.key(user_id=admin, models=[callable_model], allowed_scope="personal"),
            "viewer_personal": scenario.key(
                user_id=scenario.user(user_role="proxy_admin_viewer"), models=[callable_model], allowed_scope="personal"
            ),
            "admin_unscoped": scenario.key(user_id=admin),
        }

        responses: Final = {name: gateway.request("GET", route, key=key) for name, key in keys.items()}
        assert {name: response.status_code for name, response in responses.items()} == dict.fromkeys(keys, 200), {
            name: response.text[:300] for name, response in responses.items()
        }
        listed: Final = {
            name: {row[name_field] for row in response.json()["data"]} for name, response in responses.items()
        }
        assert listed["internal_user"] == {callable_model}
        assert listed["admin_personal"] == listed["internal_user"]
        assert listed["viewer_personal"] == listed["internal_user"]
        assert {callable_model, other_model} <= listed["admin_unscoped"]


def _role_keys(scenario: Scenario) -> dict[str, str]:
    admin: Final = scenario.user(user_role="proxy_admin")
    return {
        "internal_user": scenario.key(user_id=scenario.user(user_role="internal_user")),
        "admin_personal": scenario.key(user_id=admin, allowed_scope="personal"),
        "viewer_personal": scenario.key(
            user_id=scenario.user(user_role="proxy_admin_viewer"), allowed_scope="personal"
        ),
        "admin_unscoped": scenario.key(user_id=admin),
    }


@pytest.mark.parametrize("route", ["/v1/models", "/v1/models/{model}"])
def test_personal_key_cannot_list_the_models_of_a_team_its_owner_is_not_in(gateway: Gateway, route: str) -> None:
    with gateway.scenario() as scenario:
        team_model: Final = scenario.model()
        other_team: Final = scenario.team(models=[team_model])
        keys: Final = _role_keys(scenario)

        statuses: Final = {
            name: gateway.request(
                "GET", route.format(model=team_model), params={"team_id": other_team}, key=key
            ).status_code
            for name, key in keys.items()
        }

        assert statuses == {"internal_user": 403, "admin_personal": 403, "viewer_personal": 403, "admin_unscoped": 200}


@pytest.mark.parametrize(
    ("route", "name_field"),
    [("/model/info", "model_name"), ("/v1/model/info", "model_name"), ("/model_group/info", "model_group")],
)
def test_personal_key_sees_the_model_info_rows_and_access_an_internal_user_sees(
    gateway: Gateway, route: str, name_field: str
) -> None:
    with gateway.scenario() as scenario:
        other_team: Final = scenario.team()
        seeded: Final = {
            "public": scenario.model(),
            "undiscoverable": scenario.model(model_info={"discoverable": False}),
            "other_team": scenario.model(model_info={"team_id": other_team}),
        }
        keys: Final = _role_keys(scenario)

        responses: Final = {name: gateway.request("GET", route, key=key) for name, key in keys.items()}
        assert {name: response.status_code for name, response in responses.items()} == dict.fromkeys(keys, 200), {
            name: response.text[:300] for name, response in responses.items()
        }
        seen: Final = {
            name: sorted(
                (
                    row[name_field],
                    row.get("model_info", {}).get("direct_access"),
                    row.get("model_info", {}).get("access_via_team_ids"),
                )
                for row in response.json()["data"]
                if row[name_field] in seeded.values()
            )
            for name, response in responses.items()
        }
        assert seen["admin_personal"] == seen["internal_user"]
        assert seen["viewer_personal"] == seen["internal_user"]
        assert seen["admin_unscoped"] != seen["internal_user"]
        assert seeded["public"] in {name for name, _, _ in seen["internal_user"]}


def _team_capped_proxy_config(directory: Path) -> Path:
    base: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / "personal-key-model-access-from-teams.yaml"
    path.write_text(
        yaml.safe_dump(
            {**base, "litellm_settings": {**base["litellm_settings"], "personal_key_model_access_from_teams": True}}
        )
    )
    return path


def test_personal_key_of_an_admin_is_capped_to_its_owners_team_models(gateway: Gateway, tmp_path: Path) -> None:
    with (
        owned_proxy(gateway, tmp_path, {}, config=_team_capped_proxy_config(tmp_path)) as candidate,
        candidate.scenario() as scenario,
    ):
        team_model: Final = scenario.model()
        outside_model: Final = scenario.model()
        team: Final = scenario.team(models=[team_model])
        owners: Final = {role: scenario.user(user_role=role) for role in ("proxy_admin", "internal_user")}
        added: Final = candidate.request(
            "POST",
            "/team/member_add",
            {"team_id": team, "member": [{"role": "user", "user_id": owner} for owner in owners.values()]},
        )
        assert added.status_code == 200, added.text
        keys: Final = {
            "internal_personal": scenario.key(user_id=owners["internal_user"], allowed_scope="personal"),
            "admin_personal": scenario.key(user_id=owners["proxy_admin"], allowed_scope="personal"),
            "admin_unscoped": scenario.key(user_id=owners["proxy_admin"]),
        }
        seeded: Final = {team_model: "team", outside_model: "outside"}

        def reach(key: str) -> dict[str, object]:
            listed: Final = candidate.request("GET", "/v1/models", key=key)
            described: Final = candidate.request("GET", "/v1/model/info", key=key)
            assert (listed.status_code, described.status_code) == (200, 200), (listed.text, described.text)
            return {
                "listed": sorted(seeded[row["id"]] for row in listed.json()["data"] if row["id"] in seeded),
                "described": sorted(
                    {seeded[row["model_name"]] for row in described.json()["data"] if row["model_name"] in seeded}
                ),
                "called": {
                    name: candidate.request(
                        "POST",
                        "/v1/chat/completions",
                        {"model": model, "messages": [{"role": "user", "content": "team model cap"}]},
                        key=key,
                    ).status_code
                    for model, name in seeded.items()
                },
            }

        seen: Final = {name: reach(key) for name, key in keys.items()}

        capped: Final = {"listed": ["team"], "described": ["team"], "called": {"team": 200, "outside": 403}}
        assert seen == {
            "internal_personal": capped,
            "admin_personal": capped,
            "admin_unscoped": {
                "listed": ["outside", "team"],
                "described": ["outside", "team"],
                "called": {"team": 200, "outside": 200},
            },
        }


def test_personal_key_keeps_its_narrower_allowed_routes(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        owner: Final = scenario.user(user_role="internal_user")
        personal: Final = scenario.key(
            user_id=owner, models=[model], allowed_routes=["/v1/models"], allowed_scope="personal"
        )
        assert gateway.request("GET", "/v1/models", key=personal).status_code == 200
        refused: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "outside allowed_routes"}]},
            key=personal,
        )
        assert refused.status_code in (401, 403), refused.text
        assert not _denied_by_scope(refused), refused.text


def test_personal_key_reads_only_its_owners_daily_activity(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role="proxy_admin")
        other: Final = scenario.user(user_role="internal_user")
        personal: Final = scenario.key(user_id=owner, allowed_scope="personal")
        uncapped: Final = scenario.key(user_id=owner)
        seeded: Final = (_daily_row(owner, 1.25), _daily_row(other, 4.5))
        insert_daily_rows(seeded, database_url=gateway.database_url)
        scenario.cleanups.callback(delete_daily_rows, seeded, database_url=gateway.database_url)
        window: Final = {"start_date": DAY, "end_date": DAY}

        def total_spend(key: str, **filters: str) -> float:
            response: Final = gateway.request("GET", "/user/daily/activity", params={**window, **filters}, key=key)
            assert response.status_code == 200, response.text
            return float(str(object_value(object_value(response.json())["metadata"])["total_spend"]))

        assert total_spend(uncapped, user_id=other) == pytest.approx(4.5)
        assert total_spend(personal) == pytest.approx(1.25)
        assert total_spend(personal, user_id=owner) == pytest.approx(1.25)
        assert _denied_by_scope(
            gateway.request("GET", "/user/daily/activity", params={**window, "user_id": other}, key=personal)
        )


@pytest.mark.parametrize(("promoted", "demoted"), (("proxy_admin", "internal_user"), ("internal_user", "proxy_admin")))
def test_personal_scope_survives_owner_role_changes(gateway: Gateway, promoted: str, demoted: str) -> None:
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role=demoted)
        personal: Final = scenario.key(user_id=owner, allowed_scope="personal")
        assert gateway.request("GET", "/key/info", key=personal).is_success
        gateway.post("/user/update", {"user_id": owner, "user_role": promoted})
        assert _denied_by_scope(gateway.request("GET", "/user/list", key=personal))
        own: Final = gateway.request("GET", "/key/info", key=personal)
        assert own.is_success, own.text
        assert object_value(own.json()["info"])["allowed_scope"] == "personal"


def test_only_an_uncapped_proxy_admin_grants_or_clears_personal_scope(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        admin: Final = scenario.user(user_role="proxy_admin")
        admin_key: Final = scenario.key(user_id=admin)
        viewer: Final = scenario.user(user_role="proxy_admin_viewer")
        viewer_key: Final = scenario.key(user_id=viewer)
        member: Final = scenario.user(user_role="internal_user")
        member_key: Final = scenario.key(user_id=member)
        team: Final = scenario.team()

        for caller in (viewer_key, member_key):
            minted: Final = gateway.request("POST", "/key/generate", {"allowed_scope": "personal"}, key=caller)
            assert minted.status_code == 403, minted.text
        applied: Final = gateway.request(
            "POST", "/key/update", {"key": member_key, "allowed_scope": "personal"}, key=member_key
        )
        assert applied.status_code == 403, applied.text
        assert gateway.request("GET", "/key/list", key=member_key).is_success

        ownerless: Final = gateway.request("POST", "/key/generate", {"allowed_scope": "personal"})
        assert ownerless.status_code == 400, ownerless.text
        service_account: Final = gateway.request(
            "POST", "/key/service-account/generate", {"team_id": team, "allowed_scope": "personal"}
        )
        assert service_account.status_code == 400, service_account.text
        unknown: Final = gateway.request("POST", "/key/generate", {"user_id": member, "allowed_scope": "team"})
        assert unknown.status_code == 422, unknown.text

        gateway.post("/key/update", {"key": member_key, "allowed_scope": "personal"}, key=admin_key)
        assert _denied_by_scope(gateway.request("GET", "/key/list", key=member_key))
        gateway.post("/key/update", {"key": member_key, "allowed_scope": None}, key=admin_key)
        assert gateway.request("GET", "/key/list", key=member_key).is_success


def test_a_null_scope_that_changes_nothing_is_handled_like_an_omitted_one(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team()
        team_admin: Final = scenario.member(team, role="admin")
        admin_key: Final = scenario.key(user_id=team_admin, team_id=team)
        unscoped: Final = scenario.key(user_id=team_admin, team_id=team)
        personal: Final = scenario.key(user_id=team_admin, team_id=team, allowed_scope="personal")

        generated: Final = gateway.request(
            "POST", "/key/generate", {"team_id": team, "allowed_scope": None}, key=admin_key
        )
        assert generated.status_code == 200, generated.text
        scenario.cleanups.callback(scenario.delete_key, str(generated.json()["key"]))
        outcomes: Final = {
            name: gateway.request("POST", "/key/update", {"key": unscoped, "tpm_limit": 10, **fields}, key=admin_key)
            for name, fields in (("omitted", {}), ("null", {"allowed_scope": None}))
        }
        assert outcomes["null"].status_code == outcomes["omitted"].status_code == 200, outcomes["null"].text

        refusals: Final = {
            "set": gateway.request(
                "POST", "/key/update", {"key": unscoped, "allowed_scope": "personal"}, key=admin_key
            ),
            "clear": gateway.request("POST", "/key/update", {"key": personal, "allowed_scope": None}, key=admin_key),
            "mint": gateway.request(
                "POST", "/key/generate", {"team_id": team, "allowed_scope": "personal"}, key=admin_key
            ),
        }
        assert {
            name: (response.status_code, response.json()["error"]["param"]) for name, response in refusals.items()
        } == {
            "set": (403, "allowed_scope"),
            "clear": (403, "allowed_scope"),
            "mint": (403, "allowed_scope"),
        }, {name: response.text for name, response in refusals.items()}


def test_personal_scope_needs_an_owner_that_is_a_stored_user(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role="internal_user")
        missing: Final = f"{owner}-never-created"
        absent_owner_key: Final = str(gateway.post("/key/generate", {"user_id": missing})["key"])
        scenario.cleanups.callback(scenario.delete_key, absent_owner_key)
        personal: Final = scenario.key(user_id=owner, allowed_scope="personal")

        refusals: Final = {
            "generate": gateway.request("POST", "/key/generate", {"user_id": missing, "allowed_scope": "personal"}),
            "enable": gateway.request("POST", "/key/update", {"key": absent_owner_key, "allowed_scope": "personal"}),
            "transfer": gateway.request("POST", "/key/update", {"key": personal, "user_id": missing}),
        }
        assert {path: response.status_code for path, response in refusals.items()} == {
            "generate": 400,
            "enable": 400,
            "transfer": 400,
        }, {path: response.text for path, response in refusals.items()}
        info: Final = object_value(gateway.request("GET", "/key/info", key=personal).json()["info"])
        assert (info["user_id"], info["allowed_scope"]) == (owner, "personal")
        assert gateway.request("POST", "/key/update", {"key": personal, "models": []}).is_success


def test_personal_key_cannot_impersonate(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role="proxy_admin")
        subject: Final = scenario.user(user_role="internal_user")
        personal: Final = scenario.key(user_id=owner, permissions={"impersonate": True}, allowed_scope="personal")
        response: Final = gateway.request(
            "GET", "/key/info", key=personal, headers={"X-LiteLLM-Impersonate-User": subject}
        )
        assert _denied_by_scope(response), response.text


def test_regenerated_personal_key_stays_personal(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role="proxy_admin")
        personal: Final = str(gateway.post("/key/generate", {"user_id": owner, "allowed_scope": "personal"})["key"])
        rotated: Final = str(gateway.post(f"/key/{personal}/regenerate", {})["key"])
        scenario.cleanups.callback(scenario.delete_key, rotated)
        assert _denied_by_scope(gateway.request("GET", "/user/list", key=rotated))
        info: Final = gateway.request("GET", "/key/info", key=rotated)
        assert object_value(info.json()["info"])["allowed_scope"] == "personal"


@pytest.mark.parametrize("path", ["/key/update", "/key/{key}/regenerate"])
def test_service_account_key_stays_unscoped_when_an_update_replaces_its_metadata(gateway: Gateway, path: str) -> None:
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role="internal_user")
        service_key: Final = str(gateway.post("/key/service-account/generate", {"team_id": scenario.team()})["key"])
        scenario.cleanups.callback(scenario.delete_key, service_key)

        refused: Final = gateway.request(
            "POST",
            path.format(key=service_key),
            {"key": service_key, "allowed_scope": "personal", "user_id": owner, "metadata": {}},
        )

        assert refused.status_code == 400, refused.text
        info: Final = object_value(gateway.request("GET", "/key/info", key=service_key).json()["info"])
        assert (info["allowed_scope"], object_value(info["metadata"]).get("service_account_id") is not None) == (
            None,
            True,
        )


_CUSTOM_AUTH_DOUBLE: Final = """
import os

from fastapi import Request

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth


async def user_api_key_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
    admin = LitellmUserRoles.PROXY_ADMIN
    model = os.environ["INTEGRATION_SCOPE_MODEL"]
    if api_key == os.environ["LITELLM_MASTER_KEY"]:
        return UserAPIKeyAuth(api_key=api_key, user_role=admin)
    if api_key == os.environ["INTEGRATION_SCOPE_KEYED"]:
        return UserAPIKeyAuth(api_key=api_key, user_role=admin, models=[model], allowed_scope="personal")
    if api_key == os.environ["INTEGRATION_SCOPE_BARE"]:
        return UserAPIKeyAuth(user_id="integration-scope-bare", user_role=admin, models=[model], allowed_scope="personal")
    if api_key == os.environ["INTEGRATION_SCOPE_UNSCOPED"]:
        return UserAPIKeyAuth(api_key=api_key, user_role=admin, models=[model])
    raise Exception("unknown caller")
"""


def _custom_auth_proxy_config(directory: Path) -> Path:
    (directory / "scope_custom_auth_double.py").write_text(_CUSTOM_AUTH_DOUBLE)
    base: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / "personal-scope-custom-auth.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **base,
                "general_settings": {
                    **base["general_settings"],
                    "custom_auth": "scope_custom_auth_double.user_api_key_auth",
                },
            }
        )
    )
    return path


def test_custom_auth_identity_with_personal_scope_is_held_to_it_with_or_without_an_api_key(
    gateway: Gateway, tmp_path: Path
) -> None:
    callable_model: Final = f"integration-{uuid.uuid4().hex}"
    callers: Final = {name: f"custom-{name}-{uuid.uuid4().hex}" for name in ("keyed", "bare", "unscoped")}
    overrides: Final = {
        "INTEGRATION_SCOPE_MODEL": callable_model,
        **{f"INTEGRATION_SCOPE_{name.upper()}": caller for name, caller in callers.items()},
    }
    with (
        owned_proxy(gateway, tmp_path, overrides, config=_custom_auth_proxy_config(tmp_path)) as candidate,
        candidate.scenario() as scenario,
    ):
        scenario.model(name=callable_model)
        other_model: Final = scenario.model()

        outside: Final = {name: candidate.request("GET", "/user/list", key=caller) for name, caller in callers.items()}
        assert {name: _denied_by_scope(response) for name, response in outside.items()} == {
            "keyed": True,
            "bare": True,
            "unscoped": False,
        }, {name: (response.status_code, response.text[:300]) for name, response in outside.items()}
        assert outside["unscoped"].status_code == 200, outside["unscoped"].text[:300]

        inside: Final = {
            name: candidate.request("GET", "/v1/models", params={"scope": "expand"}, key=caller)
            for name, caller in callers.items()
        }
        assert {name: response.status_code for name, response in inside.items()} == dict.fromkeys(callers, 200), {
            name: response.text[:300] for name, response in inside.items()
        }
        listed: Final = {name: {model["id"] for model in response.json()["data"]} for name, response in inside.items()}
        assert listed["keyed"] == {callable_model}
        assert listed["bare"] == {callable_model}
        assert {callable_model, other_model} <= listed["unscoped"]

        called: Final = {
            name: candidate.request(
                "POST",
                "/v1/chat/completions",
                {"model": callable_model, "messages": [{"role": "user", "content": "custom auth scope"}]},
                key=caller,
            ).status_code
            for name, caller in callers.items()
        }
        assert called == dict.fromkeys(callers, 200)
