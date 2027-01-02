"""The agents a member may propose changes to, on real proxies: the list against the route that takes a proposal."""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import chain
from types import MappingProxyType
from typing import Final

import httpx2 as httpx
import jwt
import psycopg
import pytest
from pydantic import JsonValue

from tests.integration._support.agent_changes import CONFIGURED_AGENT, REDACTED, ROOT, Fleet, Site, card, fleet
from tests.integration._support.client import (
    JSON_OBJECT,
    gateway_from_environment,
    object_value,
    string_value,
)
from tests.integration._support.process import graceful_stop_seconds

pytestmark: Final = pytest.mark.timeout(8 * graceful_stop_seconds() + 300)

_LIST: Final = f"{ROOT}/agents"
_SECRET: Final = "protected-value-" + "x" * 8
_TEAMS: Final = ("open", "naming", "grouped", "empty_rule", "blocked")
_LIMITS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "only_changes": ("/v1/change_requests",),
        "only_one_change": ("/v1/change_requests/{change_id}",),
        "only_the_list": (_LIST,),
        "agent_routes": ("agent_routes",),
        "llm_routes": ("llm_api_routes",),
    }
)


@pytest.fixture(scope="module")
def booted(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Fleet]:
    with gateway_from_environment() as shared, fleet(shared, tmp_path_factory.mktemp("editable")) as running:
        yield running


@dataclass(frozen=True)
class Company:
    """Teams with different agent rules, agents of every kind, and every sort of key one member can hold."""

    booted: Fleet
    agents: Mapping[str, str]
    teams: Mapping[str, str]
    keys: Mapping[tuple[str, str], str] = field(repr=False)

    def names(self, ids: frozenset[str]) -> frozenset[str]:
        return frozenset(name for name, agent_id in self.agents.items() if agent_id in ids)

    def listing(self, key: str, team: str, site: Site) -> httpx.Response:
        return self.booted.at(site).request("GET", _LIST, key=key, params={"team_id": self.teams[team]})

    def listed(self, key: str, team: str, site: Site) -> frozenset[str]:
        answer: Final = self.listing(key, team, site)
        if answer.status_code != 200:
            assert answer.status_code in (401, 403), answer.text
            return frozenset()
        return self.names(frozenset(string_value(row["agent_id"]) for row in answer.json()))

    def proposes(self, key: str, team: str, agent: str, site: Site) -> bool:
        """Whether an edit that names the agent's own version is taken."""
        with psycopg.connect(self.booted.database) as db:
            found: Final = db.execute(
                'SELECT version FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (self.agents[agent],)
            ).fetchone()
        body: Final[dict[str, JsonValue]] = {
            "resource_type": "agent",
            "team_id": self.teams[team],
            "resource_id": self.agents[agent],
            "made_from": 0 if found is None else found[0],
            "change": {"agent_card_params": {"description": uuid.uuid4().hex}},
        }
        answer: Final = self.booted.at(site).request("POST", ROOT, body, key=key)
        assert answer.status_code in (201, 400, 401, 403, 404, 409, 503), answer.text
        return answer.status_code == 201


def _company(booted: Fleet, db: psycopg.Connection[tuple[object, ...]]) -> Company:
    gateway: Final = booted.at("on")

    def admin(path: str, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        return gateway.post(path, body)

    def agent(label: str, **settings: JsonValue) -> str:
        name: Final = f"{label}-{uuid.uuid4().hex}"
        return string_value(
            admin(
                "/v1/agents",
                {
                    "agent_name": name,
                    "agent_card_params": card(name, "first", booted.peer.url + "/"),
                    "litellm_params": {"api_key": _SECRET, "model": "gpt-4o", "cost_per_query": 0.25},
                    "static_headers": {"X-Protected": _SECRET},
                    **settings,
                },
            )["agent_id"]
        )

    group: Final = "ops-" + uuid.uuid4().hex
    agents: Final = {
        "named": agent("named"),
        "grouped": agent("grouped"),
        "plain": agent("plain"),
        "managed": agent("managed"),
        "disabled": agent("disabled"),
        "unreadable": agent("unreadable"),
    }
    db.execute(
        'UPDATE "LiteLLM_AgentsTable" SET agent_access_groups = %s WHERE agent_id = %s', ([group], agents["grouped"])
    )
    for label in ("managed", "disabled"):
        db.execute(
            'UPDATE "LiteLLM_AgentsTable" SET identity_managed = true, enabled = %s WHERE agent_id = %s',
            (label == "managed", agents[label]),
        )
        db.execute(
            'INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision) '
            "VALUES (%s, 'microsoft_entra', 'issuer', %s, 'client', 'one')",
            (agents[label], agents[label]),
        )
    db.execute(
        'UPDATE "LiteLLM_AgentsTable" SET kill_switch = \'"not an object"\' WHERE agent_id = %s',
        (agents["unreadable"],),
    )

    def user(role: str) -> str:
        return string_value(
            admin("/user/new", {"user_id": f"person-{uuid.uuid4().hex}", "user_role": role, "auto_create_key": False})[
                "user_id"
            ]
        )

    def key(**fields: JsonValue) -> str:
        return string_value(admin("/key/generate", fields)["key"])

    member, lead, viewer, boss, outsider = (
        user("internal_user"),
        user("internal_user"),
        user("internal_user_viewer"),
        user("proxy_admin"),
        user("internal_user"),
    )
    rules: Final[Mapping[str, Mapping[str, JsonValue]]] = {
        "open": {},
        "naming": {"agents": [agents["named"], agents["managed"], agents["disabled"], agents["unreadable"]]},
        "grouped": {"agent_access_groups": [group]},
        "empty_rule": {"agents": []},
        "blocked": {},
    }

    def team(label: str) -> str:
        identity: Final = string_value(admin("/team/new", {"team_alias": f"{label}-{uuid.uuid4().hex}"})["team_id"])
        tuple(
            admin("/team/member_add", {"team_id": identity, "member": {"role": "user", "user_id": person}})
            for person in (member, lead, viewer, boss)
        )
        # Naming a team admin through the API needs a licence.
        db.execute(
            "UPDATE \"LiteLLM_TeamTable\" SET members_with_roles = (SELECT jsonb_agg(CASE WHEN m->>'user_id' = %s "
            'THEN m || \'{"role": "admin"}\' ELSE m END) FROM jsonb_array_elements(members_with_roles) AS m) '
            "WHERE team_id = %s",
            (lead, identity),
        )
        if rules[label]:
            admin("/team/update", {"team_id": identity, "object_permission": dict(rules[label])})
        return identity

    teams: Final = MappingProxyType({label: team(label) for label in _TEAMS})

    email: Final = f"{member}@example.com"
    password: Final = f"Aa1!{uuid.uuid4().hex}"
    admin("/user/update", {"user_id": member, "user_email": email, "password": password})
    db.execute('UPDATE "LiteLLM_UserTable" SET password_reset_required = false WHERE user_id = %s', (member,))
    login: Final = gateway.client.post("/v2/login", json={"username": email, "password": password})
    assert login.status_code == 200, login.text
    session: Final = string_value(
        object_value(JSON_OBJECT.validate_python(_claims(string_value(login.json()["token"]))))["key"]
    )

    def keys_of(label: str, team_id: str) -> Mapping[tuple[str, str], str]:
        return {
            ("member", label): key(user_id=member, team_id=team_id),
            ("team_admin", label): key(user_id=lead, team_id=team_id),
            ("proxy_admin", label): key(user_id=boss, team_id=team_id),
            ("viewer", label): key(user_id=viewer, team_id=team_id),
            ("outsider", label): key(user_id=outsider, team_id=None),
            ("no_team", label): key(user_id=member),
            ("narrow", label): key(
                user_id=member, team_id=team_id, object_permission={"agents": [agents["plain"], agents["named"]]}
            ),
            ("dashboard", label): session,
            **{
                (limit, label): key(user_id=member, team_id=team_id, allowed_routes=list(routes))
                for limit, routes in _LIMITS.items()
            },
        }

    keys: Final = MappingProxyType(
        dict(chain.from_iterable(keys_of(label, team_id).items() for label, team_id in teams.items()))
    )
    admin("/team/block", {"team_id": teams["blocked"]})
    return Company(booted, MappingProxyType({**agents, "configured": _configured_id(booted)}), teams, keys)


def _claims(token: str) -> object:
    return jwt.decode(token, options={"verify_signature": False})


def _configured_id(booted: Fleet) -> str:
    listed: Final = booted.at("on").request("GET", "/v1/agents")
    return next(row["agent_id"] for row in listed.json() if row["agent_name"] == CONFIGURED_AGENT)


@pytest.fixture(scope="module")
def company(booted: Fleet) -> Iterator[Company]:
    with psycopg.connect(booted.database, autocommit=True) as db:
        yield _company(booted, db)


@pytest.mark.parametrize("site", ["on", "deny"])
def test_every_listed_agent_can_be_proposed_to_and_no_other(company: Company, site: Site) -> None:
    listed: Final = {case: company.listed(key, case[1], site) for case, key in company.keys.items()}
    accepted: Final = {
        case: frozenset(agent for agent in company.agents if company.proposes(key, case[1], agent, site))
        for case, key in company.keys.items()
    }
    assert listed == accepted
    found: Final = {case: agents for case, agents in listed.items() if agents}
    open_everything: Final = frozenset({"named", "grouped", "plain"})
    naming: Final = frozenset({"named", "managed"})
    for who in ("member", "team_admin", "proxy_admin", "dashboard", "only_changes", "agent_routes"):
        assert found.get((who, "open"), frozenset()) == (frozenset() if site == "deny" else open_everything), who
        assert found.get((who, "naming"), frozenset()) == naming, who
        assert found.get((who, "grouped"), frozenset()) == {"grouped"}, who
    assert found[("narrow", "naming")] == {"named"}
    assert {who for who, _ in found}.isdisjoint({"viewer", "outsider", "no_team", "only_one_change", "llm_routes"})
    assert not any(label == "blocked" for _, label in found)


def test_an_entry_holds_the_version_and_leaves_out_what_a_member_may_not_see(company: Company) -> None:
    answer: Final = company.listing(company.keys[("member", "naming")], "naming", "on")
    assert answer.status_code == 200, answer.text
    assert _SECRET not in answer.text
    entry: Final = next(row for row in answer.json() if row["agent_id"] == company.agents["named"])
    assert set(entry) == {"agent_id", "agent_name", "version", "agent_card_params", "litellm_params"}
    assert (entry["version"], entry["agent_card_params"]["description"]) == (1, "first")
    assert "url" not in entry["agent_card_params"]
    assert entry["litellm_params"]["api_key"] == REDACTED
    assert entry["litellm_params"]["model"] == "gpt-4o"
    assert "static_headers" not in entry


@pytest.mark.parametrize("params", [{}, {"team_id": ""}, {"team_id": "a\x00b"}])
def test_the_list_needs_a_team(company: Company, params: Mapping[str, str]) -> None:
    key: Final = company.keys[("member", "open")]
    answer: Final = company.booted.at("on").request("GET", _LIST, key=key, params=dict(params))
    detail: Final = object_value(JSON_OBJECT.validate_json(answer.content)["detail"])
    assert (answer.status_code, detail["field"]) == (400, "team_id")


def test_the_list_is_missing_while_change_requests_are_off(company: Company) -> None:
    key: Final = company.keys[("member", "open")]
    for site in ("off", "absent"):
        assert company.listing(key, "open", site).status_code == 404
