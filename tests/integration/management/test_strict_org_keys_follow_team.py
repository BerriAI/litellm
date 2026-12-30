"""With ``general_settings.strict_organization_membership`` on, a key that belongs to a team uses the team's
organization, whatever organization the key itself stores. With it off the key's own organization wins."""

import json
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final, LiteralString

import httpx
import psycopg
import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually, object_value, string_value
from integration._support.database import write_rows
from integration._support.process import OwnedState, owned_proxy
from integration._support.wire import Reply, Wire, wire_server
from psycopg import sql
from pydantic import JsonValue
from redis import Redis

_CACHE_MESSAGE_SECONDS: Final = 30
_ORGANIZATION_BUDGET: Final = 0.06


def _auth_cache_subscribers() -> int:
    with Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"])) as cache:
        return cache.pubsub_numsub("litellm_proxy.auth_cache_invalidation")[0][1]


@contextmanager
def _strict_proxy(gateway: Gateway, directory: Path, refusals: Wire) -> Iterator[Gateway]:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["general_settings"]["strict_organization_membership"] = True
    config["litellm_settings"]["callbacks"] = ["integration._support.rejection_probe.probe"]
    path: Final = directory / "strict-org-keys.yaml"
    path.write_text(yaml.safe_dump(config))
    subscribers: Final = _auth_cache_subscribers()
    with owned_proxy(
        gateway,
        directory,
        {"REJECTION_PROBE_URL": refusals.url},
        config=path,
        state=OwnedState.SHARED_WITH_WORKER,
    ) as proxy:
        eventually(_auth_cache_subscribers, lambda count: count > subscribers)
        yield proxy


@pytest.fixture(scope="module")
def refusals() -> Iterator[Wire]:
    """Receives what the strict proxies hand their logging callback for every request they refuse."""
    with wire_server(lambda _: Reply()) as sink:
        yield sink


@pytest.fixture(scope="module")
def strict_proxies(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory, refusals: Wire
) -> Iterator[tuple[Gateway, Gateway]]:
    """Two proxies with the setting on, sharing the database and Redis of ``gateway``, which has it off."""
    with (
        _strict_proxy(session_gateway, tmp_path_factory.mktemp("strict-org-keys-first"), refusals) as first,
        _strict_proxy(session_gateway, tmp_path_factory.mktemp("strict-org-keys-second"), refusals) as second,
    ):
        yield first, second


def _chat(proxy: Gateway, model: str, key: str) -> httpx.Response:
    return proxy.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": f"strict {uuid.uuid4().hex}"}]},
        key=key,
    )


def _charged_organization(proxy: Gateway, model: str, key: str) -> str | None:
    """The organization the spend log of a new request names, or ``None`` for a request charged to none."""
    served: Final = _chat(proxy, model, key)
    assert served.status_code == 200, served.text
    rows: Final = eventually(
        lambda: proxy.rows(
            'SELECT organization_id FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (served.json()["id"],)
        ),
        lambda found: len(found) == 1,
        seconds=70,
    )
    organization: Final = rows[0]["organization_id"]
    return string_value(organization) if organization else None


def _shown_organization(proxy: Gateway, key: str) -> JsonValue:
    return object_value(proxy.get("/key/info", {"key": key})["info"])["organization_id"]


def _pinned_key(gateway: Gateway, scenario: Scenario, team: str | None, organization: str) -> str:
    """A key that names ``organization`` itself, as it was stored before the setting was turned on."""
    key: Final = scenario.key(**({} if team is None else {"team_id": team}))
    gateway.post("/key/update", {"key": key, "organization_id": organization})
    assert _shown_organization(gateway, key) == organization
    return key


def _over_budget_organization(scenario: Scenario, model: str) -> str:
    organization: Final = scenario.organization(max_budget=_ORGANIZATION_BUDGET)
    spender: Final = scenario.key(organization_id=organization)
    eventually(lambda: _chat(scenario.gateway, model, spender), lambda answer: answer.status_code == 422, seconds=70)
    return organization


def _hash(key: str) -> str:
    return sha256(key.encode()).hexdigest()


def _organization_to_delete(gateway: Gateway, scenario: Scenario) -> str:
    created: Final = gateway.post("/organization/new", {"organization_alias": f"integration-{uuid.uuid4().hex}"})
    organization: Final = string_value(created["organization_id"])
    scenario.cleanups.callback(scenario.delete_budget, string_value(created["budget_id"]))
    scenario.cleanups.callback(gateway.request, "DELETE", "/organization/delete", {"organization_ids": [organization]})
    return organization


def _unlisted_team(gateway: Gateway, organization: str) -> str:
    """A team the test deletes together with its organization, so nothing cleans it up."""
    return string_value(
        gateway.post("/team/new", {"team_alias": uuid.uuid4().hex, "organization_id": organization})["team_id"]
    )


def _priced_model(scenario: Scenario) -> str:
    return scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)


def test_a_key_pinned_to_another_organization_is_charged_to_its_teams(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        pinned: Final = scenario.organization()
        teams: Final = scenario.organization()
        key: Final = _pinned_key(gateway, scenario, scenario.team(organization_id=teams), pinned)

        assert tuple(_charged_organization(proxy, model, key) for proxy in strict_proxies) == (teams, teams)


def test_with_the_setting_off_a_pinned_key_is_charged_to_the_organization_it_names(
    gateway: Gateway, peer: Gateway
) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        pinned: Final = scenario.organization()
        key: Final = _pinned_key(gateway, scenario, scenario.team(organization_id=scenario.organization()), pinned)

        assert tuple(_charged_organization(proxy, model, key) for proxy in (gateway, peer)) == (pinned, pinned)


def test_a_key_with_no_team_stays_in_the_organization_it_names(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        own: Final = scenario.organization()
        key: Final = scenario.key(organization_id=own)

        assert tuple(_charged_organization(proxy, model, key) for proxy in strict_proxies) == (own, own)


def test_requests_on_another_proxy_follow_a_team_that_moves(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = strict_proxies
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        old: Final = scenario.organization()
        new: Final = scenario.organization()
        team: Final = scenario.team(organization_id=old)
        key: Final = scenario.key(team_id=team)
        assert _shown_organization(gateway, key) == old
        assert tuple(_charged_organization(proxy, model, key) for proxy in strict_proxies) == (old, old)

        first.post("/team/update", {"team_id": team, "organization_id": new})

        assert _charged_organization(first, model, key) == new
        assert (
            eventually(
                lambda: _charged_organization(second, model, key),
                lambda charged: charged == new,
                seconds=_CACHE_MESSAGE_SECONDS,
                return_last_on_timeout=True,
            )
            == new
        )


def _status_on_both_after_a_move(
    proxies: tuple[Gateway, Gateway], model: str, key: str, team: str, organization: str, expected: int
) -> tuple[int, int]:
    first, second = proxies
    first.post("/team/update", {"team_id": team, "organization_id": organization})
    return (
        _chat(first, model, key).status_code,
        eventually(
            lambda: _chat(second, model, key).status_code,
            lambda status: status == expected,
            seconds=_CACHE_MESSAGE_SECONDS,
            return_last_on_timeout=True,
        ),
    )


def test_the_organization_budget_that_refuses_a_key_is_its_teams(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    with gateway.scenario() as scenario:
        model: Final = _priced_model(scenario)
        exhausted: Final = _over_budget_organization(scenario, model)
        within: Final = scenario.organization()
        team: Final = scenario.team(organization_id=exhausted)
        key: Final = scenario.key(team_id=team)
        assert tuple(_chat(proxy, model, key).status_code for proxy in strict_proxies) == (422, 422)

        assert _status_on_both_after_a_move(strict_proxies, model, key, team, within, 200) == (200, 200)
        assert _status_on_both_after_a_move(strict_proxies, model, key, team, exhausted, 422) == (422, 422)


def test_the_organization_rate_limit_that_refuses_a_key_is_its_teams(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    proxy, _ = strict_proxies
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        limited: Final = scenario.organization(rpm_limit=1)
        unlimited: Final = scenario.organization()
        leaves_the_limit: Final = _pinned_key(gateway, scenario, scenario.team(organization_id=unlimited), limited)
        joins_the_limit: Final = _pinned_key(gateway, scenario, scenario.team(organization_id=limited), unlimited)

        assert [_chat(proxy, model, leaves_the_limit).status_code for _ in range(4)] == [200] * 4
        assert 429 in [_chat(proxy, model, joins_the_limit).status_code for _ in range(4)]


def test_a_key_whose_team_has_no_organization_has_none(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    with gateway.scenario() as scenario:
        model: Final = _priced_model(scenario)
        exhausted: Final = _over_budget_organization(scenario, model)
        key: Final = _pinned_key(gateway, scenario, scenario.team(), exhausted)

        assert tuple(_charged_organization(proxy, model, key) for proxy in strict_proxies) == (None, None)


def test_a_refused_request_is_recorded_under_its_teams_organization(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    proxy, _ = strict_proxies
    with gateway.scenario() as scenario:
        model: Final = _priced_model(scenario)
        teams: Final = scenario.organization()
        key: Final = _pinned_key(gateway, scenario, scenario.team(organization_id=teams), scenario.organization())
        write_rows('UPDATE "LiteLLM_VerificationToken" SET spend = 1, max_budget = 0.5 WHERE token = %s', (_hash(key),))

        refused: Final = _chat(proxy, model, key)

        assert refused.status_code == 422, refused.text
        logged: Final = eventually(
            lambda: proxy.rows('SELECT organization_id FROM "LiteLLM_SpendLogs" WHERE api_key = %s', (_hash(key),)),
            lambda rows: len(rows) == 1,
            seconds=70,
        )
        counted: Final = eventually(
            lambda: proxy.rows(
                'SELECT organization_id, failed_requests::int AS failed FROM "LiteLLM_DailyOrganizationSpend" '
                "WHERE api_key = %s",
                (_hash(key),),
            ),
            lambda rows: len(rows) >= 1,
            seconds=70,
        )
        assert logged == [{"organization_id": teams}]
        assert counted == [{"organization_id": teams, "failed": 1}]


@dataclass(frozen=True, slots=True)
class _Refusal:
    setup: LiteralString
    statuses: tuple[int, int, int]


_REFUSALS: Final = {
    "blocked": _Refusal('UPDATE "LiteLLM_VerificationToken" SET blocked = true WHERE token = %s', (401, 401, 401)),
    "expired": _Refusal(
        """UPDATE "LiteLLM_VerificationToken" SET expires = '2020-01-01' WHERE token = %s""", (401, 401, 401)
    ),
    "over-its-budget": _Refusal(
        'UPDATE "LiteLLM_VerificationToken" SET spend = 1, max_budget = 0.5 WHERE token = %s', (422, 422, 422)
    ),
    "over-its-members-budget": _Refusal(
        'UPDATE "LiteLLM_TeamMembership" SET spend = 1 '
        'WHERE user_id = (SELECT user_id FROM "LiteLLM_VerificationToken" WHERE token = %s)',
        (422, 422, 422),
    ),
    "model-not-allowed": _Refusal(
        """UPDATE "LiteLLM_VerificationToken" SET models = ARRAY['another-model'] WHERE token = %s""", (403, 403, 403)
    ),
    "over-its-rate-limit": _Refusal(
        'UPDATE "LiteLLM_VerificationToken" SET rpm_limit = 1 WHERE token = %s', (200, 429, 429)
    ),
}


def _recorded_organizations(refusals: Wire, key: str, count: int) -> list[tuple[JsonValue, JsonValue]]:
    """The organization id and alias the logging callback got for each of ``count`` refusals of ``key``."""
    recorded: Final[list[tuple[JsonValue, JsonValue]]] = []

    def read() -> int:
        for request in refusals.drain():
            fields = object_value(object_value(json.loads(request.body)["standard"])["metadata"])
            if fields["user_api_key_hash"] == _hash(key):
                recorded.append((fields["user_api_key_org_id"], fields["user_api_key_org_alias"]))
        return len(recorded)

    eventually(read, lambda seen: seen >= count, seconds=30)
    return recorded


@pytest.mark.parametrize("kind", _REFUSALS)
def test_every_refusal_of_a_key_names_its_teams_organization_and_alias(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway], refusals: Wire, kind: str
) -> None:
    """The first request finds the key uncached, the later ones find it cached."""
    proxy, _ = strict_proxies
    refusal: Final = _REFUSALS[kind]
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        alias: Final = f"teams-{uuid.uuid4().hex}"
        teams: Final = scenario.organization(organization_alias=alias)
        named: Final = scenario.organization()
        team: Final = scenario.team(organization_id=teams)
        member: Final = scenario.member(team)
        key: Final = scenario.key(team_id=team, user_id=member)
        gateway.post("/key/update", {"key": key, "organization_id": named})
        gateway.post(
            "/team/member_update", {"team_id": team, "user_id": member, "max_budget_in_team": _ORGANIZATION_BUDGET}
        )
        write_rows(refusal.setup, (_hash(key),))

        answers: Final = tuple(_chat(proxy, model, key) for _ in range(3))

        assert tuple(answer.status_code for answer in answers) == refusal.statuses, [item.text for item in answers]
        refused: Final = sum(status != 200 for status in refusal.statuses)
        assert _recorded_organizations(refusals, key, refused) == [(teams, alias)] * refused


@pytest.mark.parametrize(
    "deleted",
    (
        pytest.param(("named", "teams"), id="the-organization-it-names-first"),
        pytest.param(("teams", "named"), id="its-teams-organization-first"),
        pytest.param(("teams",), id="only-its-teams-organization"),
    ),
)
def test_deleting_a_teams_organization_deletes_the_teams_keys_whatever_organization_they_name(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway], deleted: tuple[str, ...]
) -> None:
    first, second = strict_proxies
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        organizations: Final = {name: _organization_to_delete(gateway, scenario) for name in ("named", "teams")}
        team: Final = _unlisted_team(gateway, organizations["teams"])
        key: Final = string_value(gateway.post("/key/generate", {"team_id": team})["key"])
        gateway.post("/key/update", {"key": key, "organization_id": organizations["named"]})
        assert [_chat(proxy, model, key).status_code for proxy in strict_proxies] == [200, 200]

        response: Final = first.request(
            "DELETE", "/organization/delete", {"organization_ids": [organizations[name] for name in deleted]}
        )

        assert response.status_code == 200, response.text
        assert gateway.rows('SELECT team_id FROM "LiteLLM_VerificationToken" WHERE token = %s', (_hash(key),)) == []
        assert _chat(first, model, key).status_code == 401
        eventually(
            lambda: _chat(second, model, key).status_code,
            lambda status: status == 401,
            seconds=_CACHE_MESSAGE_SECONDS,
        )


@contextmanager
def _refusing_writes_made_by_other_tables(key: str) -> Iterator[None]:
    """A foreign key clears a column from a trigger of the referenced table, so the write it makes is nested."""
    name: Final = sql.Identifier(f"integration_refuse_nested_{uuid.uuid4().hex}")
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(
            sql.SQL(
                "CREATE FUNCTION {}() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
                "IF pg_trigger_depth() > 1 THEN RAISE EXCEPTION 'integration refused a nested key write'; END IF; "
                "RETURN NEW; END $$"
            ).format(name)
        )
        admin.execute(
            sql.SQL(
                'CREATE TRIGGER {} BEFORE UPDATE ON "LiteLLM_VerificationToken" FOR EACH ROW '
                "WHEN (NEW.token = {}) EXECUTE FUNCTION {}()"
            ).format(name, sql.Literal(_hash(key)), name)
        )
        try:
            yield
        finally:
            admin.execute(sql.SQL('DROP TRIGGER {} ON "LiteLLM_VerificationToken"').format(name))
            admin.execute(sql.SQL("DROP FUNCTION {}()").format(name))


def test_a_kept_key_is_already_out_of_the_organization_when_its_row_is_deleted(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    proxy, _ = strict_proxies
    with gateway.scenario() as scenario:
        deleted: Final = _organization_to_delete(gateway, scenario)
        kept: Final = _pinned_key(gateway, scenario, scenario.team(organization_id=scenario.organization()), deleted)

        with _refusing_writes_made_by_other_tables(kept):
            response: Final = proxy.request("DELETE", "/organization/delete", {"organization_ids": [deleted]})

        assert response.status_code == 200, response.text
        assert gateway.rows(
            'SELECT organization_id FROM "LiteLLM_VerificationToken" WHERE token = %s', (_hash(kept),)
        ) == [{"organization_id": None}]


def test_deleting_an_organization_keeps_the_keys_of_a_team_that_left_it(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = strict_proxies
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        created: Final = gateway.post("/organization/new", {"organization_alias": f"integration-{uuid.uuid4().hex}"})
        scenario.cleanups.callback(scenario.delete_budget, string_value(created["budget_id"]))
        deleted: Final = string_value(created["organization_id"])
        remaining: Final = scenario.organization()
        still_there: Final = string_value(
            gateway.post("/team/new", {"team_alias": uuid.uuid4().hex, "organization_id": deleted})["team_id"]
        )
        left: Final = _pinned_key(gateway, scenario, scenario.team(organization_id=remaining), deleted)
        without_team: Final = string_value(gateway.post("/key/generate", {"organization_id": deleted})["key"])
        of_deleted_team: Final = string_value(gateway.post("/key/generate", {"team_id": still_there})["key"])
        keys: Final = (left, without_team, of_deleted_team)
        assert [_chat(proxy, model, key).status_code for proxy in strict_proxies for key in keys] == [200] * 6

        response: Final = first.request("DELETE", "/organization/delete", {"organization_ids": [deleted]})
        assert response.status_code == 200, response.text

        rows: Final = gateway.rows(
            'SELECT token, organization_id FROM "LiteLLM_VerificationToken" WHERE token IN (%s, %s, %s)',
            (_hash(left), _hash(without_team), _hash(of_deleted_team)),
        )
        assert rows == [{"token": _hash(left), "organization_id": None}]
        assert [_chat(first, model, key).status_code for key in keys] == [200, 401, 401]
        assert _charged_organization(second, model, left) == remaining
        for key in (without_team, of_deleted_team):
            eventually(
                lambda gone=key: _chat(second, model, gone).status_code,
                lambda status: status == 401,
                seconds=_CACHE_MESSAGE_SECONDS,
            )


def test_with_the_setting_off_deleting_an_organization_deletes_every_key_that_names_it(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        created: Final = gateway.post("/organization/new", {"organization_alias": f"integration-{uuid.uuid4().hex}"})
        scenario.cleanups.callback(scenario.delete_budget, string_value(created["budget_id"]))
        deleted: Final = string_value(created["organization_id"])
        team: Final = scenario.team(organization_id=scenario.organization())
        key: Final = string_value(gateway.post("/key/generate", {"team_id": team})["key"])
        gateway.post("/key/update", {"key": key, "organization_id": deleted})

        response: Final = gateway.request("DELETE", "/organization/delete", {"organization_ids": [deleted]})

        assert response.status_code == 200, response.text
        assert gateway.rows('SELECT token FROM "LiteLLM_VerificationToken" WHERE token = %s', (_hash(key),)) == []


def test_updating_a_team_key_stores_its_teams_organization(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    proxy, _ = strict_proxies
    with gateway.scenario() as scenario:
        named: Final = scenario.organization()
        teams: Final = scenario.organization()
        key: Final = scenario.key(team_id=scenario.team(organization_id=teams))

        proxy.post("/key/update", {"key": key, "organization_id": named})

        assert _shown_organization(proxy, key) == teams


def test_moving_a_key_to_another_team_stores_the_new_teams_organization(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    proxy, _ = strict_proxies
    with gateway.scenario() as scenario:
        new: Final = scenario.organization()
        old_team: Final = scenario.team(organization_id=scenario.organization())
        new_team: Final = scenario.team(organization_id=new)
        team_with_no_organization: Final = scenario.team()
        key: Final = scenario.key(team_id=old_team)

        proxy.post("/key/update", {"key": key, "team_id": new_team})
        assert _shown_organization(proxy, key) == new

        proxy.post("/key/update", {"key": key, "team_id": team_with_no_organization})
        assert _shown_organization(proxy, key) is None


def test_regenerating_a_team_key_stores_its_teams_organization(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    proxy, _ = strict_proxies
    with gateway.scenario() as scenario:
        named: Final = scenario.organization()
        teams: Final = scenario.organization()
        team: Final = scenario.team(organization_id=teams)
        created: Final = string_value(gateway.post("/key/generate", {"team_id": team})["key"])

        regenerated: Final = string_value(
            proxy.post("/key/regenerate", {"key": created, "organization_id": named})["key"]
        )
        scenario.cleanups.callback(scenario.delete_key, regenerated)

        assert _shown_organization(proxy, regenerated) == teams


@pytest.mark.parametrize("bulk", (pytest.param(False, id="key-update"), pytest.param(True, id="key-bulk-update")))
def test_an_update_that_names_no_organization_stores_the_teams(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway], bulk: bool
) -> None:
    proxy, _ = strict_proxies
    with gateway.scenario() as scenario:
        teams: Final = scenario.organization()
        key: Final = _pinned_key(gateway, scenario, scenario.team(organization_id=teams), scenario.organization())

        proxy.post(
            "/key/bulk_update" if bulk else "/key/update",
            {"keys": [{"key": key, "max_budget": 5}]} if bulk else {"key": key, "max_budget": 5},
        )

        assert _shown_organization(proxy, key) == teams


@pytest.mark.parametrize("sends_a_body", (True, False), ids=("body-with-only-the-key", "no-body"))
def test_regenerating_with_no_fields_stores_the_teams_organization(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway], sends_a_body: bool
) -> None:
    proxy, _ = strict_proxies
    with gateway.scenario() as scenario:
        teams: Final = scenario.organization()
        named: Final = scenario.organization()
        team: Final = scenario.team(organization_id=teams)
        key: Final = string_value(gateway.post("/key/generate", {"team_id": team})["key"])
        gateway.post("/key/update", {"key": key, "organization_id": named})

        response: Final = (
            proxy.request("POST", "/key/regenerate", {"key": key})
            if sends_a_body
            else proxy.request("POST", f"/key/{key}/regenerate")
        )
        assert response.status_code == 200, response.text
        regenerated: Final = string_value(response.json()["key"])
        scenario.cleanups.callback(scenario.delete_key, regenerated)

        assert _shown_organization(proxy, regenerated) == teams


def test_a_key_leaving_its_team_is_held_to_the_limit_of_the_organization_it_names(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    proxy, _ = strict_proxies
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        limited: Final = scenario.organization(metadata={"model_tpm_limit": {model: 100}})
        key: Final = scenario.key(team_id=scenario.team(organization_id=scenario.organization()))

        response: Final = proxy.request(
            "POST",
            "/key/update",
            {
                "key": key,
                "team_id": None,
                "organization_id": limited,
                "tpm_limit_type": "guaranteed_throughput",
                "model_tpm_limit": {model: 200},
            },
        )

        assert response.status_code == 400, response.text
        assert "greater than organization TPM limit=100" in response.text


def test_generating_a_team_key_stores_its_teams_organization(
    gateway: Gateway, strict_proxies: tuple[Gateway, Gateway]
) -> None:
    proxy, _ = strict_proxies
    with gateway.scenario() as scenario:
        named: Final = scenario.organization()
        teams: Final = scenario.organization()
        team: Final = scenario.team(organization_id=teams)

        created: Final = string_value(proxy.post("/key/generate", {"team_id": team, "organization_id": named})["key"])
        scenario.cleanups.callback(scenario.delete_key, created)

        assert _shown_organization(proxy, created) == teams
