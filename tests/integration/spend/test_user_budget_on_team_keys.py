import base64
import json
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import (
    Gateway,
    Scenario,
    eventually,
    gateway_from_environment,
    object_value,
    string_value,
)
from integration._support.database import read_rows
from integration._support.mcp import EntryPoint, McpCaller, mcp_peer, register_mcp
from integration._support.process import owned_proxy
from integration._support.prometheus_series import scrape
from integration._support.wire import Reply, wire_server
from integration.spend._partial_stream import DELIVERED_PIECES, broken_stream, failure_spend, priced_model
from integration.spend._partial_stream import peer as partial_stream_peer
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.shares_worker_state

_BASE_CONFIG: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
_TEAM_RATES: Final = (0.001, 0.002)
_PERSONAL_RATES: Final = (0.0001, 0.0002)
_OVER_BUDGET_PERSONAL_RATES: Final = (0.002, 0.004)
_PERSONAL_BUDGET: Final = 0.05
_USER_SPEND: Final = 'SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=%s'
_TEAM_SPEND: Final = (
    'SELECT t.spend AS team_spend, m.spend AS member_spend FROM "LiteLLM_TeamTable" t '
    'JOIN "LiteLLM_TeamMembership" m ON m.team_id = t.team_id WHERE t.team_id=%s AND m.user_id=%s'
)
_DAILY_USER_SPEND: Final = 'SELECT COALESCE(SUM(spend), 0) AS spend FROM "LiteLLM_DailyUserSpend" WHERE user_id=%s'
_JWT_KEY_ID: Final = "exclude-team-spend-signing-key"
_MCP_TOOL_COST: Final = 0.25
_TEAM_TABLE_SPEND: Final = 'SELECT spend FROM "LiteLLM_TeamTable" WHERE team_id=%s'
_WINDOW_ROW_SPEND: Final = 'SELECT spend FROM "LiteLLM_BudgetWindowSpend" WHERE entity_id=%s AND window_duration=%s'
_KEY_SPEND_LOG_TOTAL: Final = 'SELECT COALESCE(SUM(spend), 0) AS spend FROM "LiteLLM_SpendLogs" WHERE api_key=%s'
_REMAINING_USER_BUDGET: Final = "litellm_remaining_user_budget_metric"
_GAUGE_BUDGET: Final = 10.0
_EMBEDDING_COST_PER_TOKEN: Final = 0.001
_MCP_HEADER_MARKER: Final = "user_api_key_team_from_mcp_header"
_JSON_LIST: Final = TypeAdapter(list[JsonValue])
_FORGED_MARKER_BODIES: Final = (
    pytest.param({"metadata": {_MCP_HEADER_MARKER: True}}, id="metadata"),
    pytest.param({"litellm_params": {"litellm_metadata": {_MCP_HEADER_MARKER: True}}}, id="litellm_params"),
)


@pytest.mark.covers("spend.user_budget.opted_in_team_key_is_denied_once_owner_budget_is_exhausted")
def test_team_key_is_denied_before_provider_once_owner_personal_budget_is_exhausted_when_opted_in(
    gateway: Gateway, tmp_path: Path
) -> None:
    configuration: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    configuration["general_settings"]["apply_user_budget_to_team_keys"] = True
    path: Final = tmp_path / "apply-user-budget-to-team-keys.yaml"
    path.write_text(yaml.safe_dump(configuration))
    with (
        owned_proxy(gateway, tmp_path, {}, config=path) as candidate,
        candidate.scenario() as scenario,
        httpx.Client(base_url=candidate.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        user: Final = scenario.user(max_budget=0.06)
        team: Final = scenario.team(models=[model])
        added: Final = candidate.request(
            "POST", "/team/member_add", {"team_id": team, "member": {"user_id": user, "role": "user"}}
        )
        assert added.status_code == 200, added.text
        key: Final = scenario.key(team_id=team, user_id=user, models=[model])
        first: Final = candidate.chat(model, key=key, text=f"owner budget {uuid.uuid4().hex}")
        assert first["usage"]["total_tokens"] == 40
        spent: Final = eventually(
            lambda: read_rows('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=%s', (user,)),
            lambda values: len(values) == 1 and float(values[0]["spend"]) >= 0.06,
            seconds=70,
        )
        assert float(spent[0]["spend"]) == pytest.approx(0.06)
        assert read_rows(
            'SELECT max_budget FROM "LiteLLM_VerificationToken" WHERE token=%s', (sha256(key.encode()).hexdigest(),)
        ) == [{"max_budget": None}]
        upstream.delete("/__observations").raise_for_status()
        denied: Final = candidate.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"over owner budget {uuid.uuid4().hex}"}]},
            key=key,
        )
        assert denied.status_code == 422 and denied.json()["error"]["type"] == "budget_exceeded", denied.text
        assert upstream.get("/__observations").json()["requests"] == []


@contextmanager
def _owned_gateway(
    directory: Path,
    general_settings: Mapping[str, JsonValue],
    environment: Mapping[str, str],
    litellm_settings: Mapping[str, JsonValue] = MappingProxyType({}),
) -> Iterator[Gateway]:
    base: Final = yaml.safe_load(_BASE_CONFIG.read_text())
    config: Final = directory / "team-spend.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **base,
                "general_settings": {**base["general_settings"], **general_settings},
                "litellm_settings": {**base["litellm_settings"], **litellm_settings},
            }
        )
    )
    with gateway_from_environment() as shared, owned_proxy(shared, directory, environment, config=config) as proxy:
        yield proxy


@pytest.fixture(scope="module", params=(True, False), ids=("ledger_on", "ledger_off"))
def excluding_gateway(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    with _owned_gateway(
        tmp_path_factory.mktemp("exclude-team-spend"),
        {
            "exclude_team_spend_from_user_spend": True,
            "use_spend_logs_ledger": request.param,
            "mcp_passthrough_trust_team_header": True,
        },
        {},
    ) as proxy:
        yield proxy


@pytest.fixture(scope="module")
def both_flags_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    with _owned_gateway(
        tmp_path_factory.mktemp("exclude-team-spend-checked"),
        {"exclude_team_spend_from_user_spend": True, "apply_user_budget_to_team_keys": True},
        {},
    ) as proxy:
        yield proxy


@pytest.fixture(scope="module")
def gauge_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    with _owned_gateway(
        tmp_path_factory.mktemp("exclude-team-spend-gauge"),
        {"exclude_team_spend_from_user_spend": True},
        {},
        {"callbacks": ["prometheus"]},
    ) as proxy:
        yield proxy


@dataclass(frozen=True, slots=True)
class JwtGateway:
    proxy: Gateway
    signing_key: rsa.RSAPrivateKey


def _jwk_integer(value: int) -> str:
    return base64.urlsafe_b64encode(value.to_bytes((value.bit_length() + 7) // 8, "big")).rstrip(b"=").decode()


@pytest.fixture(scope="module")
def jwt_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[JwtGateway]:
    signing_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    numbers: Final = signing_key.public_key().public_numbers()
    jwk: Final = {"kty": "RSA", "use": "sig", "alg": "RS256", "kid": _JWT_KEY_ID}
    jwks: Final = json.dumps({"keys": [{**jwk, "n": _jwk_integer(numbers.n), "e": _jwk_integer(numbers.e)}]}).encode()
    with (
        wire_server(lambda request: Reply(body=jwks)) as issuer,
        _owned_gateway(
            tmp_path_factory.mktemp("exclude-team-spend-jwt"),
            {
                "exclude_team_spend_from_user_spend": True,
                "enable_jwt_auth": True,
                "litellm_jwtauth": {"user_id_jwt_field": "sub", "team_id_jwt_field": "team_id"},
            },
            {"JWT_PUBLIC_KEY_URL": issuer.url + "/jwks"},
        ) as proxy,
    ):
        yield JwtGateway(proxy=proxy, signing_key=signing_key)


@dataclass(frozen=True, slots=True)
class Owner:
    user: str
    team: str
    team_model: str
    personal_model: str
    team_key: str
    personal_key: str


def _owner(
    proxy: Gateway,
    scenario: Scenario,
    personal_rates: tuple[float, float],
    user_fields: Mapping[str, JsonValue] = MappingProxyType({"max_budget": _PERSONAL_BUDGET}),
) -> Owner:
    team_model: Final = scenario.model(input_cost_per_token=_TEAM_RATES[0], output_cost_per_token=_TEAM_RATES[1])
    personal_model: Final = scenario.model(
        input_cost_per_token=personal_rates[0], output_cost_per_token=personal_rates[1]
    )
    user: Final = scenario.user(**user_fields)
    team: Final = scenario.team(models=[team_model])
    proxy.post("/team/member_add", {"team_id": team, "member": {"user_id": user, "role": "user"}})
    return Owner(
        user=user,
        team=team,
        team_model=team_model,
        personal_model=personal_model,
        team_key=scenario.key(team_id=team, user_id=user, models=[team_model]),
        personal_key=scenario.key(user_id=user, models=[personal_model]),
    )


def _cost(response: Mapping[str, JsonValue], rates: tuple[float, float]) -> float:
    usage: Final = response["usage"]
    assert isinstance(usage, dict)
    prompt: Final = usage["prompt_tokens"]
    completion: Final = usage["completion_tokens"]
    assert isinstance(prompt, int) and isinstance(completion, int)
    return prompt * rates[0] + completion * rates[1]


def _chat(proxy: Gateway, model: str, key: str) -> httpx.Response:
    return proxy.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": f"team spend {uuid.uuid4().hex}"}]},
        key=key,
    )


def _spend(proxy: Gateway, query: str, *parameters: str) -> float:
    rows: Final = proxy.rows(query, parameters)
    assert len(rows) == 1, rows
    spend: Final = rows[0]["spend"]
    assert isinstance(spend, int | float), rows
    return float(spend)


def _team_charged(proxy: Gateway, owner: Owner, cost: float) -> None:
    eventually(
        lambda: proxy.rows(_TEAM_SPEND, (owner.team, owner.user)),
        lambda rows: len(rows) == 1
        and float(str(rows[0]["team_spend"])) == pytest.approx(cost)
        and float(str(rows[0]["member_spend"])) == pytest.approx(cost),
        seconds=70,
    )


def _user_info_spend(proxy: Gateway, user: str) -> float:
    spend: Final = object_value(proxy.get("/user/info", {"user_id": user})["user_info"])["spend"]
    assert isinstance(spend, int | float), spend
    return float(spend)


def _user_charged(proxy: Gateway, owner: Owner, *possible: float) -> float:
    return eventually(
        lambda: _spend(proxy, _USER_SPEND, owner.user),
        lambda spend: any(spend == pytest.approx(total) for total in possible),
        seconds=70,
    )


def _window_usage(proxy: Gateway, user: str, duration: str) -> float:
    user_info: Final = object_value(proxy.get("/user/info", {"user_id": user})["user_info"])
    spend: Final = object_value(object_value(user_info["budget_limits_usage"])[duration])["current_spend"]
    assert isinstance(spend, int | float), user_info
    return float(spend)


def _window_row_spend(proxy: Gateway, user: str, duration: str) -> tuple[float, ...]:
    return tuple(float(str(row["spend"])) for row in proxy.rows(_WINDOW_ROW_SPEND, (user, duration)))


def _user_gauge(proxy: Gateway, user: str) -> tuple[float, ...]:
    return tuple(
        sample.value
        for sample in scrape(proxy)
        if sample.name == _REMAINING_USER_BUDGET and sample.labels.get("user") == user
    )


def test_team_key_spend_stays_out_of_the_owner_personal_spend_when_excluded(excluding_gateway: Gateway) -> None:
    proxy: Final = excluding_gateway
    with proxy.scenario() as scenario:
        owner: Final = _owner(proxy, scenario, _PERSONAL_RATES)
        team_call: Final = _chat(proxy, owner.team_model, owner.team_key)
        assert team_call.status_code == 200, team_call.text
        team_cost: Final = _cost(team_call.json(), _TEAM_RATES)
        assert team_cost > _PERSONAL_BUDGET
        _team_charged(proxy, owner, team_cost)

        personal_call: Final = _chat(proxy, owner.personal_model, owner.personal_key)
        assert personal_call.status_code == 200, personal_call.text
        personal_cost: Final = _cost(personal_call.json(), _PERSONAL_RATES)
        assert _user_charged(proxy, owner, personal_cost, personal_cost + team_cost) == pytest.approx(personal_cost)
        eventually(
            lambda: _spend(proxy, _DAILY_USER_SPEND, owner.user),
            lambda spend: spend == pytest.approx(team_cost + personal_cost),
            seconds=70,
        )
        assert proxy.rows(
            'SELECT "user", team_id FROM "LiteLLM_SpendLogs" WHERE api_key=%s',
            (sha256(owner.team_key.encode()).hexdigest(),),
        ) == [{"user": owner.user, "team_id": owner.team}]


def test_a_jwt_team_call_stays_out_of_the_caller_personal_spend_when_excluded(jwt_gateway: JwtGateway) -> None:
    proxy: Final = jwt_gateway.proxy
    with proxy.scenario() as scenario:
        owner: Final = _owner(proxy, scenario, _PERSONAL_RATES)
        issued: Final = int(time.time())
        token: Final = jwt.encode(
            {"sub": owner.user, "team_id": owner.team, "iat": issued, "exp": issued + 900},
            jwt_gateway.signing_key,
            algorithm="RS256",
            headers={"kid": _JWT_KEY_ID},
        )
        team_call: Final = _chat(proxy, owner.team_model, token)
        assert team_call.status_code == 200, team_call.text
        team_cost: Final = _cost(team_call.json(), _TEAM_RATES)
        assert team_cost > _PERSONAL_BUDGET
        _team_charged(proxy, owner, team_cost)
        assert _user_info_spend(proxy, owner.user) == 0

        personal_call: Final = _chat(proxy, owner.personal_model, owner.personal_key)
        assert personal_call.status_code == 200, personal_call.text
        personal_cost: Final = _cost(personal_call.json(), _PERSONAL_RATES)
        assert _user_charged(proxy, owner, personal_cost, personal_cost + team_cost) == pytest.approx(personal_cost)


def test_a_personal_key_mcp_call_under_a_trusted_team_header_still_charges_the_user_when_excluded(
    excluding_gateway: Gateway,
) -> None:
    proxy: Final = excluding_gateway
    with mcp_peer() as peer, proxy.scenario() as scenario:
        alias: Final = "hdr" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(
            scenario,
            peer,
            alias,
            auth_type="true_passthrough",
            mcp_info={"server_name": alias, "mcp_server_cost_info": {"default_cost_per_query": _MCP_TOOL_COST}},
        )
        user: Final = scenario.user(max_budget=_PERSONAL_BUDGET)
        team: Final = scenario.team()
        key: Final = scenario.key(user_id=user, object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(proxy, key, "server_mcp", alias, headers={"x-litellm-team-id": team})

        assert caller.call(f"{alias}-add", {"a": 2, "b": 3}).text == "5"

        eventually(
            lambda: proxy.rows(
                'SELECT "user", team_id FROM "LiteLLM_SpendLogs" WHERE api_key=%s AND call_type=%s',
                (sha256(key.encode()).hexdigest(), "call_mcp_tool"),
            ),
            lambda rows: rows == [{"user": user, "team_id": team}],
            seconds=70,
        )
        eventually(
            lambda: _spend(proxy, _USER_SPEND, user),
            lambda spend: spend == pytest.approx(_MCP_TOOL_COST),
            seconds=70,
        )
        assert proxy.rows(
            'SELECT metadata -> %s AS marker FROM "LiteLLM_SpendLogs" WHERE api_key=%s AND call_type=%s',
            ("user_api_key_team_from_mcp_header", sha256(key.encode()).hexdigest(), "call_mcp_tool"),
        ) == [{"marker": True}]

        proxy.post("/user/update", {"user_id": user, "budget_limits": [{"budget_duration": "30d", "max_budget": 10.0}]})
        user_info: Final = object_value(proxy.get("/user/info", {"user_id": user})["user_info"])
        window: Final = object_value(object_value(user_info["budget_limits_usage"])["30d"])
        assert window["current_spend"] == pytest.approx(_MCP_TOOL_COST)


def _spend_log_rows(proxy: Gateway, key: str) -> list[JsonValue]:
    listed: Final = proxy.request("GET", "/spend/logs", params={"api_key": key})
    assert listed.status_code == 200, listed.text
    return _JSON_LIST.validate_json(listed.content)


def _marker_stored_for_a_refused_call_carrying_a_forged_marker(
    proxy: Gateway, forged: Mapping[str, JsonValue]
) -> JsonValue:
    with proxy.scenario() as scenario:
        allowed: Final = scenario.model(input_cost_per_token=_TEAM_RATES[0], output_cost_per_token=_TEAM_RATES[1])
        refused: Final = scenario.model(input_cost_per_token=_TEAM_RATES[0], output_cost_per_token=_TEAM_RATES[1])
        key: Final = scenario.key(team_id=scenario.team(models=[allowed]))
        denied: Final = proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": refused, "messages": [{"role": "user", "content": f"forged {uuid.uuid4().hex}"}], **forged},
            key=key,
        )
        assert denied.status_code == 403, denied.text
        rows: Final = eventually(lambda: _spend_log_rows(proxy, key), lambda listed: len(listed) == 1, seconds=70)
        return object_value(object_value(rows[0])["metadata"]).get(_MCP_HEADER_MARKER, "absent")


@pytest.mark.parametrize("forged", _FORGED_MARKER_BODIES)
def test_a_refused_call_cannot_store_a_client_sent_mcp_header_marker_by_default(
    gateway: Gateway, forged: Mapping[str, JsonValue]
) -> None:
    assert _marker_stored_for_a_refused_call_carrying_a_forged_marker(gateway, forged) == "absent"


@pytest.mark.parametrize("forged", _FORGED_MARKER_BODIES)
def test_a_refused_call_cannot_store_a_client_sent_mcp_header_marker_when_excluded(
    excluding_gateway: Gateway, forged: Mapping[str, JsonValue]
) -> None:
    assert _marker_stored_for_a_refused_call_carrying_a_forged_marker(excluding_gateway, forged) == "absent"


def test_a_ui_session_request_still_charges_the_signed_in_user_when_excluded(excluding_gateway: Gateway) -> None:
    proxy: Final = excluding_gateway
    login: Final = proxy.client.post("/v2/login", json={"username": "admin", "password": proxy.key})
    assert login.status_code == 200, login.text
    session_key: Final = string_value(
        jwt.decode(string_value(login.json()["token"]), options={"verify_signature": False})["key"]
    )
    session: Final = proxy.rows(
        'SELECT user_id, team_id FROM "LiteLLM_VerificationToken" WHERE token=%s',
        (sha256(session_key.encode()).hexdigest(),),
    )
    assert len(session) == 1 and session[0]["team_id"] == "litellm-dashboard", session
    user: Final = string_value(session[0]["user_id"])
    with proxy.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=_TEAM_RATES[0], output_cost_per_token=_TEAM_RATES[1])
        before: Final = _spend(proxy, _USER_SPEND, user)
        call: Final = _chat(proxy, model, session_key)
        assert call.status_code == 200, call.text
        cost: Final = _cost(call.json(), _TEAM_RATES)
        eventually(lambda: _spend(proxy, _USER_SPEND, user), lambda spend: spend >= before + cost - 1e-9, seconds=70)


def test_team_key_spend_still_counts_toward_the_owner_personal_spend_by_default(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        owner: Final = _owner(gateway, scenario, _PERSONAL_RATES)
        team_call: Final = _chat(gateway, owner.team_model, owner.team_key)
        assert team_call.status_code == 200, team_call.text
        team_cost: Final = _cost(team_call.json(), _TEAM_RATES)
        _team_charged(gateway, owner, team_cost)
        _user_charged(gateway, owner, team_cost)


def test_personal_budget_still_gates_team_keys_on_personal_spend_only_when_both_are_on(
    both_flags_gateway: Gateway,
) -> None:
    proxy: Final = both_flags_gateway
    with proxy.scenario() as scenario:
        owner: Final = _owner(proxy, scenario, _OVER_BUDGET_PERSONAL_RATES)
        first: Final = _chat(proxy, owner.team_model, owner.team_key)
        assert first.status_code == 200, first.text
        first_cost: Final = _cost(first.json(), _TEAM_RATES)
        assert first_cost > _PERSONAL_BUDGET
        _team_charged(proxy, owner, first_cost)

        second: Final = _chat(proxy, owner.team_model, owner.team_key)
        assert second.status_code == 200, second.text
        team_cost: Final = first_cost + _cost(second.json(), _TEAM_RATES)
        _team_charged(proxy, owner, team_cost)

        personal: Final = _chat(proxy, owner.personal_model, owner.personal_key)
        assert personal.status_code == 200, personal.text
        personal_cost: Final = _cost(personal.json(), _OVER_BUDGET_PERSONAL_RATES)
        assert _user_charged(proxy, owner, personal_cost, personal_cost + team_cost) == pytest.approx(personal_cost)

        denied: Final = _chat(proxy, owner.team_model, owner.team_key)
        assert denied.status_code == 422 and denied.json()["error"]["type"] == "budget_exceeded", denied.text


def test_a_personal_budget_window_counts_only_personal_spend_when_excluded(excluding_gateway: Gateway) -> None:
    proxy: Final = excluding_gateway
    with proxy.scenario() as scenario:
        owner: Final = _owner(
            proxy,
            scenario,
            _PERSONAL_RATES,
            {"budget_limits": [{"budget_duration": "1d", "max_budget": _PERSONAL_BUDGET}]},
        )
        team_call: Final = _chat(proxy, owner.team_model, owner.team_key)
        assert team_call.status_code == 200, team_call.text
        team_cost: Final = _cost(team_call.json(), _TEAM_RATES)
        assert team_cost > _PERSONAL_BUDGET
        _team_charged(proxy, owner, team_cost)

        personal_call: Final = _chat(proxy, owner.personal_model, owner.personal_key)
        assert personal_call.status_code == 200, personal_call.text
        personal_cost: Final = _cost(personal_call.json(), _PERSONAL_RATES)
        live: Final = eventually(
            lambda: _window_usage(proxy, owner.user, "1d"),
            lambda spend: spend in (pytest.approx(personal_cost), pytest.approx(personal_cost + team_cost)),
            seconds=70,
        )
        assert live == pytest.approx(personal_cost)
        stored: Final = eventually(
            lambda: _window_row_spend(proxy, owner.user, "1d"),
            lambda rows: len(rows) == 1
            and rows[0] in (pytest.approx(personal_cost), pytest.approx(personal_cost + team_cost)),
            seconds=70,
        )
        assert stored == (pytest.approx(personal_cost),)


def test_a_window_added_after_team_spend_is_rebuilt_from_personal_spend_only_when_excluded(
    excluding_gateway: Gateway,
) -> None:
    proxy: Final = excluding_gateway
    with proxy.scenario() as scenario:
        owner: Final = _owner(proxy, scenario, _PERSONAL_RATES, {})
        team_call: Final = _chat(proxy, owner.team_model, owner.team_key)
        assert team_call.status_code == 200, team_call.text
        team_cost: Final = _cost(team_call.json(), _TEAM_RATES)
        _team_charged(proxy, owner, team_cost)
        first: Final = _chat(proxy, owner.personal_model, owner.personal_key)
        assert first.status_code == 200, first.text
        first_cost: Final = _cost(first.json(), _PERSONAL_RATES)
        _user_charged(proxy, owner, first_cost, first_cost + team_cost)

        proxy.post(
            "/user/update", {"user_id": owner.user, "budget_limits": [{"budget_duration": "30d", "max_budget": 10.0}]}
        )
        assert _window_usage(proxy, owner.user, "30d") == pytest.approx(first_cost)

        second: Final = _chat(proxy, owner.personal_model, owner.personal_key)
        assert second.status_code == 200, second.text
        personal_total: Final = first_cost + _cost(second.json(), _PERSONAL_RATES)
        seeded: Final = eventually(
            lambda: _window_row_spend(proxy, owner.user, "30d"),
            lambda rows: len(rows) == 1 and rows[0] >= personal_total - 1e-9,
            seconds=70,
        )
        assert seeded[0] < team_cost, seeded


@pytest.mark.parametrize("entry", ("rest", "server_mcp"))
def test_a_team_key_mcp_tool_call_stays_out_of_the_owner_personal_spend_when_excluded(
    excluding_gateway: Gateway, entry: EntryPoint
) -> None:
    proxy: Final = excluding_gateway
    with mcp_peer() as peer, proxy.scenario() as scenario:
        alias: Final = "tk" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(
            scenario,
            peer,
            alias,
            auth_type="none",
            mcp_info={"server_name": alias, "mcp_server_cost_info": {"default_cost_per_query": _MCP_TOOL_COST}},
        )
        owner: Final = _owner(proxy, scenario, _PERSONAL_RATES)
        proxy.post("/team/update", {"team_id": owner.team, "object_permission": {"mcp_servers": [identity]}})
        team_key: Final = scenario.key(
            team_id=owner.team, user_id=owner.user, object_permission={"mcp_servers": [identity]}
        )
        caller: Final = McpCaller(proxy, team_key, entry, alias)

        called: Final = (
            caller.call("add", {"a": 2, "b": 3}, server_id=identity)
            if entry == "rest"
            else caller.call(f"{alias}-add", {"a": 2, "b": 3})
        )
        assert called.text == "5", called

        eventually(
            lambda: proxy.rows(
                'SELECT "user", team_id FROM "LiteLLM_SpendLogs" WHERE api_key=%s AND call_type=%s',
                (sha256(team_key.encode()).hexdigest(), "call_mcp_tool"),
            ),
            lambda rows: rows == [{"user": owner.user, "team_id": owner.team}],
            seconds=70,
        )
        eventually(
            lambda: _spend(proxy, _TEAM_TABLE_SPEND, owner.team),
            lambda spend: spend == pytest.approx(_MCP_TOOL_COST),
            seconds=70,
        )
        personal_call: Final = _chat(proxy, owner.personal_model, owner.personal_key)
        assert personal_call.status_code == 200, personal_call.text
        personal_cost: Final = _cost(personal_call.json(), _PERSONAL_RATES)
        assert _user_charged(proxy, owner, personal_cost, personal_cost + _MCP_TOOL_COST) == pytest.approx(
            personal_cost
        )


def test_a_personal_key_tool_search_under_a_trusted_team_header_still_charges_the_user_when_excluded(
    excluding_gateway: Gateway,
) -> None:
    proxy: Final = excluding_gateway
    with mcp_peer() as peer, proxy.scenario() as scenario:
        alias: Final = "ts" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(
            scenario, peer, alias, auth_type="true_passthrough", mcp_info={"server_name": alias}
        )
        embedding_model: Final = scenario.model(
            model="openai/text-embedding-3-small", input_cost_per_token=_EMBEDDING_COST_PER_TOKEN
        )
        user: Final = scenario.user(max_budget=_GAUGE_BUDGET)
        team: Final = scenario.team()
        key: Final = scenario.key(
            user_id=user,
            models=[embedding_model],
            object_permission={
                "mcp_servers": [identity],
                "mcp_tool_search_enabled": True,
                "mcp_tool_search_ranking": "embedding",
                "mcp_tool_search_embedding_model": embedding_model,
            },
        )
        caller: Final = McpCaller(proxy, key, "mcp", headers={"x-litellm-team-id": team, "x-mcp-servers": alias})

        found: Final = caller.call("mcp_tool_search", {"query": "add"})
        assert f"{alias}-add" in [tool["name"] for tool in json.loads(found.text or "[]")], found

        hashed: Final = sha256(key.encode()).hexdigest()
        embedding_rows: Final = eventually(
            lambda: proxy.rows(
                'SELECT "user", team_id, spend FROM "LiteLLM_SpendLogs" WHERE api_key=%s AND call_type=%s',
                (hashed, "aembedding"),
            ),
            lambda rows: len(rows) >= 1,
            seconds=70,
        )
        assert {(row["user"], row["team_id"]) for row in embedding_rows} == {(user, team)}, embedding_rows
        charged: Final = eventually(
            lambda: (_spend(proxy, _USER_SPEND, user), _spend(proxy, _KEY_SPEND_LOG_TOTAL, hashed)),
            lambda pair: pair[1] > 0 and pair[0] == pytest.approx(pair[1]),
            seconds=70,
        )
        assert charged[1] > 0, charged


@pytest.mark.timeout(240)
def test_a_broken_team_key_stream_stays_out_of_the_owner_personal_spend_when_excluded(
    excluding_gateway: Gateway,
) -> None:
    proxy: Final = excluding_gateway
    with wire_server(partial_stream_peer(DELIVERED_PIECES)) as wire, proxy.scenario() as scenario:
        model: Final = priced_model(scenario, wire)
        user: Final = scenario.user(max_budget=_PERSONAL_BUDGET)
        team: Final = scenario.team(models=[model])
        proxy.post("/team/member_add", {"team_id": team, "member": {"user_id": user, "role": "user"}})
        team_key: Final = scenario.key(team_id=team, user_id=user, models=[model])
        personal_key: Final = scenario.key(user_id=user, models=[model])

        broken_stream(proxy, model, team_key)
        (broken_cost,) = failure_spend(proxy, team_key)
        assert broken_cost > 0
        eventually(
            lambda: _spend(proxy, _TEAM_TABLE_SPEND, team),
            lambda spend: spend == pytest.approx(broken_cost),
            seconds=70,
        )

        personal_call: Final = _chat(proxy, model, personal_key)
        assert personal_call.status_code == 200, personal_call.text
        personal_cost: Final = _cost(personal_call.json(), (0.001, 0.002))
        assert eventually(
            lambda: _spend(proxy, _USER_SPEND, user),
            lambda spend: spend in (pytest.approx(personal_cost), pytest.approx(personal_cost + broken_cost)),
            seconds=70,
        ) == pytest.approx(personal_cost)


def test_a_team_key_call_leaves_the_owner_remaining_budget_gauge_alone_when_excluded(
    gauge_gateway: Gateway,
) -> None:
    proxy: Final = gauge_gateway
    with proxy.scenario() as scenario:
        owner: Final = _owner(proxy, scenario, _PERSONAL_RATES, {"max_budget": _GAUGE_BUDGET})
        first: Final = _chat(proxy, owner.personal_model, owner.personal_key)
        assert first.status_code == 200, first.text
        first_cost: Final = _cost(first.json(), _PERSONAL_RATES)
        _user_charged(proxy, owner, first_cost)

        team_call: Final = _chat(proxy, owner.team_model, owner.team_key)
        assert team_call.status_code == 200, team_call.text
        _team_charged(proxy, owner, _cost(team_call.json(), _TEAM_RATES))

        second: Final = _chat(proxy, owner.personal_model, owner.personal_key)
        assert second.status_code == 200, second.text
        expected: Final = _GAUGE_BUDGET - first_cost - _cost(second.json(), _PERSONAL_RATES)
        gauge: Final = eventually(
            lambda: _user_gauge(proxy, owner.user),
            lambda values: any(value == pytest.approx(expected) for value in values),
            seconds=70,
        )
        assert all(value == pytest.approx(expected) for value in gauge), gauge
