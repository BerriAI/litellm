import json
import os
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from litellm.litellm_core_utils.model_latest_aliases import expand_model_latest_alias
from tests.integration._support.client import Gateway, Scenario, eventually, object_value, string_value
from tests.integration._support.daily_activity import (
    DAY,
    activity_of_key,
    assert_key_reported,
    daily_rows,
    key_metadata,
    key_no_key_table_holds,
    seeded_metrics,
    user_row,
)
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.process import owned_proxy

TOKENS: Final = "/management/v1/personal_access_tokens"
TOKEN_PREFIX: Final = "sk-pat-"
INFERENCE: Final = "inference.invoke"
MODELS: Final = "models.read"
USAGE: Final = "usage.read"
ALL_SCOPES: Final = (INFERENCE, MODELS, USAGE)
CONFIG: Final = TypeAdapter(dict[str, dict[str, JsonValue] | list[JsonValue]])


class _Error(BaseModel):
    model_config = ConfigDict(frozen=True)

    message: str
    type: str
    param: str | None
    code: str


class _ErrorResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    error: _Error


@dataclass(frozen=True, slots=True)
class _Token:
    token_id: str
    secret: str


def _digest(secret: str) -> str:
    return sha256(secret.encode()).hexdigest()


def _token_rows(gateway: Gateway, token_id: str) -> list[dict[str, JsonValue]]:
    return gateway.rows(
        'SELECT token_hash, user_id, grants FROM "LiteLLM_PersonalAccessToken" WHERE token_id=%s', (token_id,)
    )


def _revoke_if_present(gateway: Gateway, token_id: str) -> None:
    response: Final = gateway.request("DELETE", f"{TOKENS}/{token_id}")
    assert response.status_code in (204, 404), response.text
    assert _token_rows(gateway, token_id) == []


def _create(
    gateway: Gateway,
    creator: str,
    scopes: Sequence[str] = ALL_SCOPES,
    duration: str | None = None,
    name: str | None = None,
) -> httpx.Response:
    return gateway.request(
        "POST",
        TOKENS,
        {
            "name": f"integration-{uuid.uuid4().hex}" if name is None else name,
            "scopes": list(scopes),
            **({} if duration is None else {"duration": duration}),
        },
        key=creator,
    )


def _mint(
    gateway: Gateway,
    scenario: Scenario,
    creator: str,
    scopes: Sequence[str] = ALL_SCOPES,
    duration: str | None = None,
    name: str | None = None,
) -> _Token:
    response: Final = _create(gateway, creator, scopes, duration, name)
    assert response.status_code == 201, response.text
    body: Final = object_value(response.json())
    token_id: Final = string_value(body["token_id"])
    scenario.cleanups.callback(_revoke_if_present, gateway, token_id)
    return _Token(token_id, string_value(body["token"]))


def _chat(gateway: Gateway, model: str, credential: str, text: str, fallbacks: Sequence[str] = ()) -> httpx.Response:
    return gateway.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            **({"fallbacks": list(fallbacks)} if fallbacks else {}),
        },
        key=credential,
    )


def _models(gateway: Gateway, credential: str, **params: str) -> httpx.Response:
    return gateway.request("GET", "/v1/models", key=credential, params=params)


def _listed(response: httpx.Response) -> tuple[str, ...]:
    assert response.status_code == 200, response.text
    entries: Final = response.json()["data"]
    assert isinstance(entries, list), response.text
    return tuple(sorted(string_value(object_value(entry)["id"]) for entry in entries))


def _error(response: httpx.Response) -> _Error:
    return _ErrorResponse.model_validate_json(response.content).error


def _assert_denied(response: httpx.Response, message: str) -> None:
    assert response.status_code == 403, response.text
    assert _error(response) == _Error(message=message, type="auth_error", param=None, code="403"), response.text


def _refused(gateway: Gateway, credential: str) -> httpx.Response:
    return eventually(lambda: _models(gateway, credential), lambda response: response.status_code == 401, seconds=10)


def _forget_upstream_requests(gateway: Gateway) -> None:
    httpx.delete(f"{gateway.upstream_url}/__observations", timeout=5, trust_env=False).raise_for_status()


def _upstream_requests(gateway: Gateway) -> list[JsonValue]:
    response: Final = httpx.get(f"{gateway.upstream_url}/__observations", timeout=5, trust_env=False)
    response.raise_for_status()
    requests: Final = response.json()["requests"]
    assert isinstance(requests, list)
    return requests


def _delete_user_if_present(gateway: Gateway, user_id: str) -> None:
    if gateway.rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id=%s', (user_id,)):
        assert gateway.request("POST", "/user/delete", {"user_ids": [user_id]}).status_code == 200


def _shift_user_creation(gateway: Gateway, user_id: str, seconds: int) -> None:
    write_rows(
        'UPDATE "LiteLLM_UserTable" SET created_at = created_at + make_interval(secs => %s::int) WHERE user_id = %s',
        (str(seconds), user_id),
        database_url=gateway.database_url,
    )


def _usage_keys(response: httpx.Response) -> frozenset[str]:
    assert response.status_code == 200, response.text
    days: Final = response.json()["results"]
    assert isinstance(days, list) and len(days) == 1, response.text
    return frozenset(object_value(object_value(object_value(days[0])["breakdown"])["api_keys"]))


def test_a_personal_access_token_serves_inference_billed_to_its_owner_under_its_own_hash(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        owner: Final = scenario.user(user_role="internal_user")
        alias: Final = f"integration-alias-{uuid.uuid4().hex}"
        token: Final = _mint(gateway, scenario, scenario.key(user_id=owner, key_alias=alias), name=alias)
        assert token.secret.startswith(TOKEN_PREFIX)
        assert _token_rows(gateway, token.token_id) == [
            {
                "token_hash": _digest(token.secret),
                "user_id": owner,
                "grants": [{"action": scope, "target": {"user_id": owner}} for scope in ALL_SCOPES],
            }
        ]
        response: Final = _chat(gateway, model, token.secret, f"personal access token {uuid.uuid4().hex}")
        assert response.status_code == 200, response.text
        assert response.json()["usage"]["total_tokens"] == 40
        rows: Final = eventually(
            lambda: read_rows(
                "SELECT \"user\", api_key, spend, metadata->>'user_api_key_alias' AS key_alias "
                'FROM "LiteLLM_SpendLogs" WHERE request_id=%s',
                (string_value(response.json()["id"]),),
            ),
            lambda values: len(values) == 1,
            seconds=70,
        )
        assert rows[0]["user"] == owner
        assert rows[0]["api_key"] == _digest(token.secret)
        assert rows[0]["key_alias"] == f"pat-{token.token_id}"
        assert float(str(rows[0]["spend"])) == pytest.approx(20 * 0.001 + 20 * 0.002)
        eventually(
            lambda: read_rows('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=%s', (owner,)),
            lambda values: float(str(values[0]["spend"])) == pytest.approx(20 * 0.001 + 20 * 0.002),
            seconds=70,
        )


def test_a_token_lists_and_calls_exactly_the_models_its_owners_personal_key_does(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        allowed: Final = scenario.model()
        withheld: Final = scenario.model()
        owner: Final = scenario.user(user_role="internal_user", models=[allowed])
        key: Final = scenario.key(user_id=owner)
        token: Final = _mint(gateway, scenario, key)
        assert _listed(_models(gateway, token.secret)) == _listed(_models(gateway, key)) == (allowed,)
        _forget_upstream_requests(gateway)
        refused_key: Final = _chat(gateway, withheld, key, "withheld from the key")
        refused_token: Final = _chat(gateway, withheld, token.secret, "withheld from the token")
        assert refused_key.status_code == 403, refused_key.text
        assert (refused_token.status_code, _error(refused_token)) == (403, _error(refused_key)), refused_token.text
        unserved: Final = (f"integration-unserved-{uuid.uuid4().hex}",)
        unserved_key: Final = _chat(gateway, allowed, key, "the key names an unserved fallback", unserved)
        unserved_token: Final = _chat(gateway, allowed, token.secret, "the token names an unserved fallback", unserved)
        assert unserved_key.status_code >= 400, unserved_key.text
        assert (unserved_token.status_code, unserved_token.json()) == (
            unserved_key.status_code,
            unserved_key.json(),
        ), unserved_token.text
        assert _upstream_requests(gateway) == []
        assert _chat(gateway, allowed, token.secret, "allowed for the token").status_code == 200
        assert len(_upstream_requests(gateway)) == 1


def test_a_token_is_held_to_its_owners_model_budget_exactly_as_the_owners_key_is(gateway: Gateway) -> None:
    spent_budget: Final = {"budget_limit": 0, "time_period": "1d"}
    with gateway.scenario() as scenario:
        budgeted: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        free: Final = scenario.model(input_cost_per_token=0, output_cost_per_token=0)
        unbudgeted: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        owner: Final = scenario.user(user_role="internal_user")
        write_rows(
            'UPDATE "LiteLLM_UserTable" SET model_max_budget = %s::jsonb WHERE user_id = %s',
            (json.dumps({budgeted: spent_budget, free: spent_budget}), owner),
            database_url=gateway.database_url,
        )
        key: Final = scenario.key(user_id=owner)
        token: Final = _mint(gateway, scenario, key, scopes=(INFERENCE,))

        refused_key: Final = eventually(
            lambda: _chat(gateway, budgeted, key, "the key meets the spent budget"),
            lambda response: response.status_code != 200,
            seconds=90,
        )
        assert f"LiteLLM User: {owner}, exceeded budget for model={budgeted}" in refused_key.text, refused_key.text
        _forget_upstream_requests(gateway)
        refused_token: Final = _chat(gateway, budgeted, token.secret, "the token meets the spent budget")
        assert refused_token.status_code == refused_key.status_code, refused_token.text
        assert _error(refused_token) == _error(refused_key), refused_token.text
        assert _upstream_requests(gateway) == []
        for served in (free, unbudgeted):
            assert _chat(gateway, served, key, "the key is served").status_code == 200
            assert _chat(gateway, served, token.secret, "the token is served").status_code == 200


def test_a_token_is_held_to_a_budget_on_the_model_its_requested_alias_resolves_to(gateway: Gateway) -> None:
    latest_alias: Final = "anthropic/claude-opus-latest"
    versioned: Final = expand_model_latest_alias(latest_alias)[1]
    spent: Final = {"budget_limit": 0, "time_period": "1d"}
    with gateway.scenario() as scenario:
        pinned: Final = scenario.model(model=versioned)
        latest: Final = scenario.model(model=latest_alias)
        owner: Final = scenario.user(user_role="internal_user")
        write_rows(
            'UPDATE "LiteLLM_UserTable" SET model_max_budget = %s::jsonb WHERE user_id = %s',
            (json.dumps({pinned: spent, versioned: spent}), owner),
            database_url=gateway.database_url,
        )
        key: Final = scenario.key(user_id=owner)
        token: Final = _mint(gateway, scenario, key, scopes=(INFERENCE,))

        refused_key: Final = eventually(
            lambda: _chat(gateway, latest, key, "the key asks for the alias"),
            lambda response: "exceeded budget for model=" in response.text,
            seconds=90,
        )
        served_as: Final = tuple(
            name
            for name in (pinned, versioned)
            if f"LiteLLM User: {owner}, exceeded budget for model={name}" in refused_key.text
        )
        assert len(served_as) == 1, refused_key.text
        refused_token: Final = _chat(gateway, latest, token.secret, "the token asks for the alias")
        assert refused_token.status_code == refused_key.status_code, refused_token.text
        assert _error(refused_token) == _error(refused_key), refused_token.text


def _chat_for_customer(gateway: Gateway, model: str, credential: str, customer: str | None) -> httpx.Response:
    return gateway.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": f"customer quota {uuid.uuid4().hex}"}],
            **({} if customer is None else {"user": customer}),
        },
        key=credential,
    )


def test_a_token_request_is_held_to_the_rate_limit_of_the_customer_it_names(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        owner: Final = scenario.user(user_role="internal_user")
        key: Final = scenario.key(user_id=owner)
        token: Final = _mint(gateway, scenario, key, scopes=(INFERENCE,))
        customer: Final = f"integration-customer-{uuid.uuid4().hex}"
        created: Final = gateway.post("/customer/new", {"user_id": customer, "rpm_limit": 1})
        scenario.cleanups.callback(gateway.post, "/customer/delete", {"user_ids": [customer]})
        scenario.cleanups.callback(scenario.delete_budget, string_value(created["budget_id"]))

        assert _chat_for_customer(gateway, model, token.secret, customer).status_code == 200
        limited: Final = (
            _chat_for_customer(gateway, model, token.secret, customer),
            _chat_for_customer(gateway, model, key, customer),
        )
        assert [response.status_code for response in limited] == [429, 429], limited[0].text
        assert [response.headers.get("rate_limited_by") for response in limited] == ["end_user", "end_user"]
        assert _chat_for_customer(gateway, model, token.secret, None).status_code == 200


def test_a_token_request_hands_the_model_the_function_tool_it_names(gateway: Gateway) -> None:
    function_tool: Final[dict[str, JsonValue]] = {
        "type": "function",
        "function": {"name": "look_up", "description": "Looks a word up", "parameters": {"type": "object"}},
    }
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        token: Final = _mint(
            gateway, scenario, scenario.key(user_id=scenario.user(user_role="internal_user")), scopes=(INFERENCE,)
        )
        _forget_upstream_requests(gateway)
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "a function tool"}], "tools": [function_tool]},
            key=token.secret,
        )
        assert response.status_code == 200, response.text
        (served,) = _upstream_requests(gateway)
        assert object_value(object_value(served)["body"])["tools"] == [function_tool], served


def test_a_token_is_refused_every_route_outside_its_three_operations(gateway: Gateway) -> None:
    refused_routes: Final[tuple[tuple[str, str, Mapping[str, JsonValue] | None], ...]] = (
        ("POST", "/key/generate", {}),
        ("GET", "/key/info", None),
        ("GET", "/user/info", None),
        ("GET", "/spend/logs", None),
        ("GET", "/model/info", None),
        ("GET", "/mcp-rest/tools/list", None),
        ("GET", "/v1/responses/resp_integration", None),
        ("POST", TOKENS, {"name": "minted by a token", "scopes": [MODELS]}),
        ("GET", TOKENS, None),
        ("DELETE", f"{TOKENS}/{uuid.uuid4().hex}", None),
    )
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role="internal_user")
        key: Final = scenario.key(user_id=owner)
        token: Final = _mint(gateway, scenario, key)
        for method, path, body in refused_routes:
            _assert_denied(
                gateway.request(method, path, body, key=token.secret),
                f"Personal access tokens cannot call {method} {path}",
            )
        assert gateway.request("GET", "/key/info", key=key).status_code == 200
        assert gateway.rows(
            'SELECT count(*)::text AS keys FROM "LiteLLM_VerificationToken" WHERE user_id=%s', (owner,)
        ) == [{"keys": "1"}]
        assert gateway.rows(
            'SELECT count(*)::text AS tokens FROM "LiteLLM_PersonalAccessToken" WHERE user_id=%s', (owner,)
        ) == [{"tokens": "1"}]


def test_a_token_granted_only_model_listing_cannot_call_a_model_or_read_usage(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        owner: Final = scenario.user(user_role="internal_user", models=[model])
        token: Final = _mint(gateway, scenario, scenario.key(user_id=owner), scopes=(MODELS,))
        assert _listed(_models(gateway, token.secret)) == (model,)
        _forget_upstream_requests(gateway)
        _assert_denied(
            _chat(gateway, model, token.secret, "not granted"),
            f"This personal access token is not granted {INFERENCE}",
        )
        assert _upstream_requests(gateway) == []
        _assert_denied(
            gateway.request(
                "GET", "/user/daily/activity", key=token.secret, params={"start_date": DAY, "end_date": DAY}
            ),
            f"This personal access token is not granted {USAGE}",
        )


def test_usage_names_a_live_tokens_spend_by_its_alias_and_owner_from_the_tokens_own_row(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"
        owner: Final = scenario.user(user_role="internal_user", user_email=email)
        token: Final = _mint(gateway, scenario, scenario.key(user_id=owner))
        billed_as: Final = _digest(token.secret)
        named: Final = key_metadata(alias=f"pat-{token.token_id}", user=owner, email=email)
        with daily_rows((user_row(owner, billed_as, DAY),)):
            for reader in (None, token.secret):
                assert_key_reported(
                    activity_of_key(gateway, "/user/daily/activity", billed_as, reader=reader),
                    billed_as,
                    DAY,
                    named,
                    seeded_metrics(1),
                )


def test_a_token_is_held_to_its_owners_rate_limit_exactly_as_the_owners_key_is(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        owner: Final = scenario.user(user_role="internal_user", rpm_limit=1)
        key: Final = scenario.key(user_id=owner)
        token: Final = _mint(gateway, scenario, key, scopes=(INFERENCE,))
        assert _chat(gateway, model, token.secret, "within the owner's rate limit").status_code == 200
        over_by_the_token: Final = _chat(gateway, model, token.secret, "over the owner's rate limit")
        over_by_the_key: Final = _chat(gateway, model, key, "over the owner's rate limit")
        assert over_by_the_key.status_code != 200, over_by_the_key.text
        assert over_by_the_token.status_code == over_by_the_key.status_code, over_by_the_token.text
        assert _error(over_by_the_token).type == _error(over_by_the_key).type, over_by_the_token.text


def test_a_token_is_held_to_its_owners_budget_exactly_as_the_owners_key_is(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        owner: Final = scenario.user(user_role="internal_user", max_budget=0.000001)
        key: Final = scenario.key(user_id=owner)
        token: Final = _mint(gateway, scenario, key, scopes=(INFERENCE,))
        assert _chat(gateway, model, token.secret, "the token spends the owner's budget").status_code == 200
        refused_key: Final = eventually(
            lambda: _chat(gateway, model, key, "the key meets the spent budget"),
            lambda response: response.status_code != 200,
            seconds=90,
        )
        refused_token: Final = _chat(gateway, model, token.secret, "the token meets the spent budget")
        assert refused_token.status_code == refused_key.status_code, refused_token.text
        assert _error(refused_token).type == _error(refused_key).type, refused_token.text


def _assert_tokens_are_refused_as_the_members_key_is(
    owned: Gateway, path: str, params: Mapping[str, str] | None, member_key: str, tokens: Sequence[str]
) -> None:
    by_the_members_key: Final = owned.request("GET", path, key=member_key, params=params)
    assert by_the_members_key.status_code != 200, by_the_members_key.text
    by_the_tokens: Final = tuple(owned.request("GET", path, key=token, params=params) for token in tokens)
    answers: Final = [refused.text for refused in by_the_tokens]
    assert {refused.status_code for refused in by_the_tokens} == {by_the_members_key.status_code}, answers
    assert {_error(refused).type for refused in by_the_tokens} == {_error(by_the_members_key).type}, answers


def test_an_admins_token_is_refused_an_admin_only_route_exactly_as_an_internal_users_key_is(
    gateway: Gateway, tmp_path: Path
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: admin_only_routes is an enterprise feature"
    base: Final = CONFIG.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    general_settings: Final = base["general_settings"]
    assert isinstance(general_settings, dict)
    config: Final = tmp_path / "admin-only-routes.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **base,
                "general_settings": {**general_settings, "admin_only_routes": ["/v1/models", "/user/daily/activity"]},
            }
        )
    )
    window: Final = {"start_date": DAY, "end_date": DAY}
    with owned_proxy(gateway, tmp_path, {}, config=config) as owned, owned.scenario() as scenario:
        admin_key: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin"))
        member_key: Final = scenario.key(user_id=scenario.user(user_role="internal_user"))
        admin_token: Final = _mint(owned, scenario, admin_key, scopes=(MODELS, USAGE))
        member_token: Final = _mint(owned, scenario, member_key, scopes=(MODELS, USAGE))
        for path, params in (("/v1/models", None), ("/user/daily/activity", window)):
            _assert_tokens_are_refused_as_the_members_key_is(
                owned, path, params, member_key, (admin_token.secret, member_token.secret)
            )
            assert owned.request("GET", path, key=admin_key, params=params).status_code == 200, path
        assert owned.request("GET", "/models", key=admin_token.secret).status_code == 200


def test_an_admins_token_reads_and_calls_only_what_an_internal_user_would(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        allowed: Final = scenario.model()
        withheld: Final = scenario.model()
        admin: Final = scenario.user(user_role="proxy_admin", models=[allowed])
        bystander: Final = scenario.user(user_role="internal_user")
        admin_key: Final = scenario.key(user_id=admin)
        token: Final = _mint(gateway, scenario, admin_key)

        assert withheld in _listed(_models(gateway, admin_key))
        assert _listed(_models(gateway, token.secret)) == (allowed,)
        assert _listed(_models(gateway, token.secret, scope="expand")) == (allowed,)
        assert _chat(gateway, withheld, admin_key, "the admin key reaches it").status_code == 200
        assert _chat(gateway, withheld, token.secret, "the admin token does not").status_code == 403

        own_spend: Final = key_no_key_table_holds()
        bystander_spend: Final = key_no_key_table_holds()
        window: Final = {"start_date": DAY, "end_date": DAY}
        with daily_rows((user_row(admin, own_spend, DAY), user_row(bystander, bystander_spend, DAY))):
            everyone: Final = gateway.request("GET", "/user/daily/activity", key=admin_key, params=window)
            assert {own_spend, bystander_spend} <= _usage_keys(everyone)
            own: Final = gateway.request("GET", "/user/daily/activity", key=token.secret, params=window)
            assert _usage_keys(own) == {own_spend}
            assert _usage_keys(
                gateway.request("GET", "/user/daily/activity", key=token.secret, params={**window, "user_id": admin})
            ) == {own_spend}
            _assert_denied(
                gateway.request(
                    "GET", "/user/daily/activity", key=token.secret, params={**window, "user_id": bystander}
                ),
                f"This personal access token is not granted {USAGE} for user {bystander}",
            )

        _assert_denied(
            gateway.request("GET", "/user/list", key=token.secret), "Personal access tokens cannot call GET /user/list"
        )
        _assert_denied(
            gateway.request("POST", "/key/generate", {}, key=token.secret),
            "Personal access tokens cannot call POST /key/generate",
        )


def test_a_revoked_token_gets_the_unknown_key_refusal_on_both_proxies(gateway: Gateway, peer: Gateway) -> None:
    unknown: Final = _models(gateway, f"sk-{uuid.uuid4().hex}")
    assert unknown.status_code == 401, unknown.text
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role="internal_user")
        key: Final = scenario.key(user_id=owner)
        token: Final = _mint(gateway, scenario, key)
        stranger_key: Final = scenario.key(user_id=scenario.user(user_role="internal_user"))
        assert [_models(proxy, token.secret).status_code for proxy in (gateway, peer)] == [200, 200]

        assert gateway.request("DELETE", f"{TOKENS}/{token.token_id}", key=stranger_key).status_code == 404
        assert _models(gateway, token.secret).status_code == 200
        listed: Final = gateway.request("GET", TOKENS, key=key)
        assert [entry["token_id"] for entry in listed.json()] == [token.token_id], listed.text
        assert token.secret not in listed.text and _digest(token.secret) not in listed.text

        revoked: Final = gateway.request("DELETE", f"{TOKENS}/{token.token_id}", key=key)
        assert revoked.status_code == 204, revoked.text
        assert _token_rows(gateway, token.token_id) == []
        assert gateway.request("GET", TOKENS, key=key).json() == []
        for proxy in (gateway, peer):
            assert _error(_refused(proxy, token.secret)) == _error(unknown)


def test_an_expired_token_is_refused_as_expired(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role="internal_user")
        token: Final = _mint(gateway, scenario, scenario.key(user_id=owner), duration="1s")
        refusal: Final = _error(_refused(gateway, token.secret))
        assert refusal.message.startswith("Authentication Error - Expired personal access token. Expiry time "), refusal
        assert (refusal.type, refusal.param, refusal.code) == ("expired_key", None, "401"), refusal


def test_a_token_whose_owner_was_deleted_is_refused(gateway: Gateway) -> None:
    owner: Final = f"integration-{uuid.uuid4().hex}"
    with gateway.scenario() as scenario:
        gateway.post("/user/new", {"user_id": owner, "user_role": "internal_user", "auto_create_key": False})
        scenario.cleanups.callback(_delete_user_if_present, gateway, owner)
        token: Final = _mint(gateway, scenario, string_value(gateway.post("/key/generate", {"user_id": owner})["key"]))
        assert _models(gateway, token.secret).status_code == 200
        assert gateway.request("POST", "/user/delete", {"user_ids": [owner]}).status_code == 200
        assert _error(_refused(gateway, token.secret)) == _Error(
            message=f"Authentication Error, User={owner} who owns this personal access token no longer exists.",
            type="auth_error",
            param=None,
            code="401",
        )


def test_a_deleted_owners_token_is_deleted_and_stays_refused_when_a_user_is_created_with_the_same_id(
    gateway: Gateway, peer: Gateway
) -> None:
    owner: Final = f"integration-{uuid.uuid4().hex}"
    user: Final[dict[str, JsonValue]] = {"user_id": owner, "user_role": "internal_user", "auto_create_key": False}
    with gateway.scenario() as scenario:
        gateway.post("/user/new", user)
        scenario.cleanups.callback(_delete_user_if_present, gateway, owner)
        _shift_user_creation(gateway, owner, seconds=-3600)
        old: Final = _mint(gateway, scenario, string_value(gateway.post("/key/generate", {"user_id": owner})["key"]))
        assert [_models(proxy, old.secret).status_code for proxy in (gateway, peer)] == [200, 200]

        assert gateway.request("POST", "/user/delete", {"user_ids": [owner]}).status_code == 200
        assert _token_rows(gateway, old.token_id) == []
        gateway.post("/user/new", user)
        new: Final = _mint(gateway, scenario, string_value(gateway.post("/key/generate", {"user_id": owner})["key"]))

        gone: Final = _Error(
            message=f"Authentication Error, User={owner} who owns this personal access token no longer exists.",
            type="auth_error",
            param=None,
            code="401",
        )
        at_once: Final = _models(gateway, old.secret)
        assert at_once.status_code == 401, at_once.text
        assert _error(at_once) == gone
        assert _error(_refused(peer, old.secret)) == gone
        listed: Final = gateway.request("GET", TOKENS, params={"user_id": owner})
        assert [entry["token_id"] for entry in listed.json()] == [new.token_id], listed.text
        assert [_models(proxy, new.secret).status_code for proxy in (gateway, peer)] == [200, 200]
        assert [_models(proxy, old.secret).status_code for proxy in (gateway, peer)] == [401, 401]


def test_a_token_authenticates_though_its_owners_row_is_stamped_later_than_the_token_itself(
    gateway: Gateway, peer: Gateway
) -> None:
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role="internal_user")
        _shift_user_creation(gateway, owner, seconds=30)
        token: Final = _mint(gateway, scenario, scenario.key(user_id=owner))
        stamps: Final = gateway.rows(
            "SELECT u.created_at > t.created_at AS owner_stamped_later, "
            "u.created_at = t.owner_created_at AS bound_to_the_owners_row "
            'FROM "LiteLLM_PersonalAccessToken" t JOIN "LiteLLM_UserTable" u ON u.user_id = t.user_id '
            "WHERE t.token_id = %s",
            (token.token_id,),
        )
        assert stamps == [{"owner_stamped_later": True, "bound_to_the_owners_row": True}]
        assert [_models(proxy, token.secret).status_code for proxy in (gateway, peer)] == [200, 200]


def test_a_token_whose_owner_carries_the_scim_deactivation_mark_is_refused(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        owner: Final = scenario.user(user_role="internal_user")
        token: Final = _mint(gateway, scenario, scenario.key(user_id=owner))
        assert _models(gateway, token.secret).status_code == 200
        gateway.post("/user/update", {"user_id": owner, "metadata": {"scim_active": False}})
        assert _error(_refused(gateway, token.secret)) == _Error(
            message=(
                f"Authentication Error, User={owner} has been deactivated via SCIM. "
                "Personal access tokens owned by this user cannot be used."
            ),
            type="auth_error",
            param=None,
            code="401",
        )


def test_an_unknown_token_shaped_key_gets_the_same_refusal_as_any_unknown_key(gateway: Gateway) -> None:
    unknown_key: Final = _models(gateway, f"sk-{uuid.uuid4().hex}")
    unknown_token: Final = _models(gateway, f"{TOKEN_PREFIX}{uuid.uuid4().hex}")
    assert unknown_key.status_code == 401, unknown_key.text
    assert (unknown_token.status_code, unknown_token.json()) == (401, unknown_key.json()), unknown_token.text
    assert _error(unknown_key).type == "token_not_found_in_db"


def test_a_virtual_key_spelled_like_a_token_still_authenticates_as_a_virtual_key(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        key: Final = scenario.key(key=f"{TOKEN_PREFIX}{uuid.uuid4().hex}", models=[model])
        for _ in range(2):
            assert _chat(gateway, model, key, "a key spelled like a token").status_code == 200
        assert gateway.request("GET", "/key/info", key=key).status_code == 200


def test_a_view_only_user_cannot_create_a_token_or_a_key(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        viewer: Final = scenario.user(user_role="internal_user_viewer")
        key: Final = scenario.key(user_id=viewer)
        refused_key: Final = gateway.request("POST", "/key/generate", {}, key=key)
        refused_token: Final = _create(gateway, key)
        assert refused_key.status_code in (401, 403), refused_key.text
        assert refused_token.status_code == refused_key.status_code, refused_token.text
        assert gateway.rows('SELECT token_id FROM "LiteLLM_PersonalAccessToken" WHERE user_id=%s', (viewer,)) == []


def test_a_key_that_hands_its_ip_allowlist_to_the_keys_it_creates_cannot_create_a_token(gateway: Gateway) -> None:
    loopback: Final[list[JsonValue]] = ["127.0.0.0/8", "::1"]
    with gateway.scenario() as scenario:
        member: Final = scenario.user(user_role="internal_user")
        allowlisted: Final = scenario.key(user_id=member, allowed_ips=loopback)
        child: Final = gateway.post("/key/generate", {}, key=allowlisted)
        scenario.cleanups.callback(gateway.post, "/key/delete", {"keys": [child["key"]]})
        assert child["allowed_ips"] == loopback, child

        refused: Final = _create(gateway, allowlisted)
        assert (refused.status_code, refused.headers["content-type"]) == (400, "application/problem+json"), refused.text
        assert object_value(refused.json())["type"] == "urn:litellm:error:key-limits-not-supported", refused.text
        assert "limits a personal access token cannot carry: allowed_ips." in refused.text
        assert gateway.rows('SELECT token_id FROM "LiteLLM_PersonalAccessToken" WHERE user_id=%s', (member,)) == []

        _ = _mint(gateway, scenario, scenario.key(user_id=member))
        admin: Final = scenario.user(user_role="proxy_admin")
        _ = _mint(gateway, scenario, scenario.key(user_id=admin, allowed_ips=loopback))


def test_the_operators_key_policy_decides_on_the_key_a_token_stands_for(gateway: Gateway, tmp_path: Path) -> None:
    base: Final = CONFIG.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    general_settings: Final = base["general_settings"]
    assert isinstance(general_settings, dict)
    message: Final = "No key may outlive an hour"
    (tmp_path / "key_policy.py").write_text(
        "from datetime import datetime, timedelta, timezone\n\n\n"
        "async def no_key_outlives_an_hour(request):\n"
        "    expires = request.effective_key.expires\n"
        "    latest = datetime.now(timezone.utc) + timedelta(hours=1)\n"
        "    allowed = request.operation != 'generate' or (expires is not None and expires <= latest)\n"
        f"    return {{'decision': allowed, 'message': {message!r}}}\n"
    )
    config: Final = tmp_path / "key-policy.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **base,
                "general_settings": {**general_settings, "custom_key_policy": "key_policy.no_key_outlives_an_hour"},
            }
        )
    )
    with owned_proxy(gateway, tmp_path, {}, config=config) as owned, owned.scenario() as scenario:
        member: Final = scenario.user(user_role="internal_user")
        member_key: Final = string_value(owned.post("/key/generate", {"user_id": member, "duration": "30m"})["key"])
        scenario.cleanups.callback(owned.post, "/key/delete", {"keys": [member_key]})
        refused: Final = (
            owned.request("POST", "/key/generate", {}, key=member_key),
            owned.request("POST", "/key/generate", {"duration": "2h"}, key=member_key),
            _create(owned, member_key),
            _create(owned, member_key, duration="2h"),
        )
        assert [(response.status_code, message in response.text) for response in refused] == [
            (403, True),
            (403, True),
            (403, True),
            (403, True),
        ], [response.text for response in refused]
        for refused_token in refused[2:]:
            assert refused_token.headers["content-type"] == "application/problem+json", refused_token.text
            assert object_value(refused_token.json())["type"] == "urn:litellm:error:key-policy-refusal"
        assert owned.rows('SELECT token_id FROM "LiteLLM_PersonalAccessToken" WHERE user_id=%s', (member,)) == []

        before: Final = datetime.now(timezone.utc)
        allowed: Final = _create(owned, member_key, duration="30m")
        assert allowed.status_code == 201, allowed.text
        scenario.cleanups.callback(_revoke_if_present, owned, string_value(allowed.json()["token_id"]))
        expires_at: Final = datetime.fromisoformat(string_value(allowed.json()["expires_at"]))
        assert before + timedelta(minutes=30) <= expires_at <= datetime.now(timezone.utc) + timedelta(minutes=30)


def test_the_personal_key_policy_hook_and_duration_cap_govern_token_creation(gateway: Gateway, tmp_path: Path) -> None:
    base: Final = CONFIG.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    litellm_settings: Final = base["litellm_settings"]
    general_settings: Final = base["general_settings"]
    assert isinstance(litellm_settings, dict) and isinstance(general_settings, dict)
    refused_name: Final = f"integration-refused-{uuid.uuid4().hex}"
    refused_user: Final = f"integration-refused-user-{uuid.uuid4().hex}"
    hook_message: Final = "This key is refused by the operator hook"
    (tmp_path / "key_generation_hook.py").write_text(
        "async def refuse_one_name_and_one_users_named_keys(data):\n"
        f"    named_by_the_user = data.user_id == {refused_user!r} and data.key_alias is not None\n"
        f"    refused = data.key_alias == {refused_name!r} or named_by_the_user\n"
        f"    return {{'decision': not refused, 'message': {hook_message!r}}}\n"
    )
    config: Final = tmp_path / "personal-key-policy.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **base,
                "general_settings": {
                    **general_settings,
                    "custom_key_generate": "key_generation_hook.refuse_one_name_and_one_users_named_keys",
                },
                "litellm_settings": {
                    **litellm_settings,
                    "key_generation_settings": {"personal_key_generation": {"allowed_user_roles": ["proxy_admin"]}},
                    "upperbound_key_generate_params": {"duration": "1h"},
                },
            }
        )
    )
    with owned_proxy(gateway, tmp_path, {}, config=config) as owned, owned.scenario() as scenario:
        admin_key: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin"))
        owned.post("/user/new", {"user_id": refused_user, "user_role": "proxy_admin", "auto_create_key": False})
        scenario.cleanups.callback(_delete_user_if_present, owned, refused_user)
        refused_users_key: Final = string_value(owned.post("/key/generate", {"user_id": refused_user})["key"])
        hook_refused: Final = (
            owned.request("POST", "/key/generate", {"key_alias": refused_name}, key=admin_key),
            owned.request(
                "POST", "/key/service-account/generate", {"team_id": scenario.team(), "key_alias": refused_name}
            ),
            _create(owned, refused_users_key),
        )
        assert [(response.status_code, hook_message in response.text) for response in hook_refused] == [
            (403, True),
            (403, True),
            (403, True),
        ], hook_refused[2].text
        assert hook_refused[2].headers["content-type"] == "application/problem+json", hook_refused[2].text
        assert owned.rows('SELECT token_id FROM "LiteLLM_PersonalAccessToken" WHERE user_id=%s', (refused_user,)) == []
        _ = _mint(owned, scenario, admin_key, name=refused_name)

        member: Final = scenario.user(user_role="internal_user")
        member_key: Final = scenario.key(user_id=member)
        refused_key: Final = owned.request("POST", "/key/generate", {}, key=member_key)
        refused_token: Final = _create(owned, member_key)
        assert (refused_key.status_code, refused_token.status_code) == (400, 400), refused_token.text
        assert refused_token.headers["content-type"] == "application/problem+json", refused_token.text
        assert "Personal key creation has been restricted by admin" in refused_token.text
        assert owned.rows('SELECT token_id FROM "LiteLLM_PersonalAccessToken" WHERE user_id=%s', (member,)) == []

        over_the_cap: Final = _create(owned, admin_key, duration="2h")
        assert over_the_cap.status_code == 400, over_the_cap.text
        before: Final = datetime.now(timezone.utc)
        capped: Final = _create(owned, admin_key)
        assert capped.status_code == 201, capped.text
        scenario.cleanups.callback(_revoke_if_present, owned, string_value(capped.json()["token_id"]))
        expires_at: Final = datetime.fromisoformat(string_value(capped.json()["expires_at"]))
        assert before + timedelta(hours=1) <= expires_at <= datetime.now(timezone.utc) + timedelta(hours=1)


@pytest.mark.parametrize(
    ("policy", "refusal"),
    [
        ("custom_key_generate", "A key needs a duration its caller chose"),
        ("required_params", "Required param duration not in data"),
    ],
)
def test_the_key_policy_is_asked_about_a_tokens_request_as_sent_exactly_as_it_is_for_a_key(
    gateway: Gateway, tmp_path: Path, policy: str, refusal: str
) -> None:
    base: Final = CONFIG.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    litellm_settings: Final = base["litellm_settings"]
    general_settings: Final = base["general_settings"]
    assert isinstance(litellm_settings, dict) and isinstance(general_settings, dict)
    (tmp_path / "duration_hook.py").write_text(
        "async def refuse_a_request_that_sends_no_duration(data):\n"
        f"    return {{'decision': data.duration is not None, 'message': {refusal!r}}}\n"
    )
    asked_by: Final[Mapping[str, tuple[Mapping[str, JsonValue], Mapping[str, JsonValue]]]] = {
        "custom_key_generate": ({"custom_key_generate": "duration_hook.refuse_a_request_that_sends_no_duration"}, {}),
        "required_params": (
            {},
            {"key_generation_settings": {"personal_key_generation": {"required_params": ["duration"]}}},
        ),
    }
    general_policy, litellm_policy = asked_by[policy]
    config: Final = tmp_path / "key-request-policy.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **base,
                "general_settings": {**general_settings, **general_policy},
                "litellm_settings": {
                    **litellm_settings,
                    **litellm_policy,
                    "default_key_generate_params": {"duration": "30d"},
                },
            }
        )
    )
    with owned_proxy(gateway, tmp_path, {}, config=config) as owned, owned.scenario() as scenario:
        member: Final = scenario.user(user_role="internal_user")
        member_key: Final = string_value(owned.post("/key/generate", {"user_id": member, "duration": "1h"})["key"])
        scenario.cleanups.callback(owned.post, "/key/delete", {"keys": [member_key]})
        key_without: Final = owned.request("POST", "/key/generate", {"user_id": member}, key=member_key)
        token_without: Final = _create(owned, member_key)
        assert key_without.status_code != 200, key_without.text
        assert token_without.status_code == key_without.status_code
        assert refusal in key_without.text and refusal in token_without.text
        assert owned.rows('SELECT token_id FROM "LiteLLM_PersonalAccessToken" WHERE user_id=%s', (member,)) == []

        key_with: Final = owned.post("/key/generate", {"user_id": member, "duration": "2h"}, key=member_key)
        scenario.cleanups.callback(owned.post, "/key/delete", {"keys": [key_with["key"]]})
        token_with: Final = _create(owned, member_key, duration="2h")
        assert token_with.status_code == 201, token_with.text
        scenario.cleanups.callback(_revoke_if_present, owned, string_value(token_with.json()["token_id"]))


def test_a_proxy_that_caps_every_new_key_refuses_a_token_that_cannot_carry_the_cap(
    gateway: Gateway, tmp_path: Path
) -> None:
    base: Final = CONFIG.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    litellm_settings: Final = base["litellm_settings"]
    assert isinstance(litellm_settings, dict)
    config: Final = tmp_path / "capped-keys.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **base,
                "litellm_settings": {
                    **litellm_settings,
                    "default_key_generate_params": {"max_budget": 0.25},
                    "upperbound_key_generate_params": {"max_budget": 0.5, "rpm_limit": 3},
                },
            }
        )
    )
    with owned_proxy(gateway, tmp_path, {}, config=config) as owned, owned.scenario() as scenario:
        member: Final = scenario.user(user_role="internal_user")
        member_key: Final = scenario.key(user_id=member)
        capped_key: Final = owned.post("/key/generate", {}, key=member_key)
        scenario.cleanups.callback(owned.post, "/key/delete", {"keys": [capped_key["key"]]})
        assert (capped_key["max_budget"], capped_key["rpm_limit"]) == (0.25, 3), capped_key
        over_the_cap: Final = owned.request("POST", "/key/generate", {"max_budget": 5}, key=member_key)
        assert over_the_cap.status_code == 400, over_the_cap.text

        refused: Final = _create(owned, member_key)
        assert (refused.status_code, refused.headers["content-type"]) == (400, "application/problem+json"), refused.text
        assert object_value(refused.json())["type"] == "urn:litellm:error:key-limits-not-supported", refused.text
        assert "limits a personal access token cannot carry: max_budget, rpm_limit." in refused.text
        assert owned.rows('SELECT token_id FROM "LiteLLM_PersonalAccessToken" WHERE user_id=%s', (member,)) == []
