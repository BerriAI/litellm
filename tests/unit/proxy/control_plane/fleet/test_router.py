from typing import Final

import httpx
import pytest
from pydantic import ValidationError

from litellm.litellm_core_utils.oauth_token_exchange import OAuthTokenExchangeConfig
from litellm.proxy.control_plane.auth.rbac import (
    EDITOR_ROLE,
    USAGE_VIEWER_ROLE,
    VIEWER_ROLE,
    build_principal,
    default_policy,
)
from litellm.proxy.control_plane.common.exceptions import service_unavailable
from litellm.proxy.control_plane.common.fanout import Failure
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient, RetryPolicy
from litellm.proxy.control_plane.dataplanes.credentials import Caller, OidcTokenExchange, ServiceTokenImpersonation
from litellm.proxy.control_plane.dataplanes.identity import USER_INFO_PATH
from litellm.proxy.control_plane.dataplanes.registry import Dataplane
from litellm.proxy.control_plane.fleet.access import RegionalUnreachable
from litellm.proxy.control_plane.fleet.keys import _status as _key_status
from litellm.proxy.control_plane.fleet.model_dataplanes import apply_model, compare
from litellm.proxy.control_plane.fleet.models import _status
from litellm.proxy.control_plane.fleet.service import fetch_teams
from litellm.proxy.control_plane.store.fleet_keys import MappedKey
from litellm.proxy.control_plane.store.fleet_models import MappedModel, ModelTarget
from litellm.proxy.control_plane.store.runtime import NOT_CONFIGURED
from litellm.types.proxy.control_plane.fleet_keys import FleetKeyLimits, KeyAdoptionProblem
from litellm.types.proxy.control_plane.fleet_models import FleetModelConfig, ModelAdoptionProblem, ModelComparison
from tests.unit.proxy.control_plane.support import MASTER_KEY, RoutedTransport, response, rig

EU_MODELS: Final = "https://eu.test/model/info"
US_MODELS: Final = "https://us.test/model/info"
EU_TEAMS: Final = "https://eu.test/team/list"
US_TEAMS: Final = "https://us.test/team/list"
EU_USER_INFO: Final = f"https://eu.test{USER_INFO_PATH}"


@pytest.mark.parametrize(("exists", "state"), [(True, "applied"), (False, "drifted")])
def test_live_model_comparison_supersedes_stale_reconcile_error(exists: bool, state: str) -> None:
    target: Final = MappedModel(
        fleet_model_id="example",
        dataplane_id="eu",
        dataplane_url="https://eu.test",
        model_id="example",
        model_name="example",
        revision="revision",
        desired=FleetModelConfig(model_name="example", litellm_params={"model": "openai/gpt-4.1"}),
        updated_by="operator",
        managed=True,
        deleted=False,
        retired=False,
        applied_revision="revision",
        attempted_revision="revision",
        last_error="Dataplane could not be reached.",
        unreachable=True,
    )
    observed: Final = _status(target, ModelComparison(exists=exists))
    assert (observed.state, observed.last_error) == (state, None)


@pytest.mark.parametrize(
    ("drifted", "failure", "state", "error"),
    [
        (False, None, "applied", None),
        (True, None, "drifted", None),
        (None, None, "unreachable", "Stored reconcile failure."),
        (None, Failure("Key missing."), "error", "Key missing."),
        (None, RegionalUnreachable("Live read timed out."), "unreachable", "Live read timed out."),
    ],
)
def test_fleet_key_status_prefers_live_observation(
    drifted: bool | None, failure: Failure | None, state: str, error: str | None
) -> None:
    target: Final = MappedKey(
        fleet_key_id="fleet-key",
        dataplane_id="eu",
        dataplane_url="https://eu.test",
        key_id="regional-key",
        key_alias="example",
        desired=FleetKeyLimits(rpm_limit=42),
        revision="revision",
        updated_by="operator",
        managed=True,
        applied_revision="revision",
        attempted_revision="revision",
        last_error="Stored reconcile failure.",
        unreachable=True,
        deleted=False,
        retired=False,
    )

    observed: Final = _key_status(target, failure=failure, drifted=drifted)
    assert (observed.state, observed.last_error) == (state, error)


@pytest.mark.asyncio
async def test_fleet_team_model_rename_sends_team_id_with_public_name() -> None:
    compare_url: Final = "https://eu.test/model/team-deployment/fleet/compare"
    patch_url: Final = "https://eu.test/model/team-deployment/update"
    stored_info: Final = {"id": "team-deployment", "db_model": True, "member_auto_router": True}
    transport: Final = RoutedTransport(
        {
            compare_url: iter(
                [
                    response(
                        200, {"exists": True, "name_differs": True, "team_id": "team-a", "team_model_info": stored_info}
                    )
                ]
            ),
            patch_url: iter([response(200, {})]),
        }
    )
    client: Final = DataplaneClient(transport=transport, timeout_seconds=1, retry=RetryPolicy(attempts=1))
    dataplane: Final = Dataplane(
        id="eu",
        name="EU",
        url="https://eu.test",
        credential=ServiceTokenImpersonation("regional-fixture"),
        credential_kinds=("service_token",),
    )
    target: Final = ModelTarget(
        dataplane_id="eu", dataplane_url=dataplane.url, model_id="team-deployment", adopted=True
    )
    desired: Final = FleetModelConfig(model_name="renamed-chat", litellm_params={"model": "openai/example"})

    actual: Final = await compare(client, dataplane, target.model_id, desired)
    assert isinstance(actual, ModelComparison)
    assert await apply_model(client, dataplane, target, desired, actual) is None
    assert transport.writes[-1] == (
        "PATCH",
        patch_url,
        {
            "model_name": "renamed-chat",
            "model_info": {"team_id": "team-a", **stored_info},
            "litellm_params_to_remove": (),
        },
    )


@pytest.mark.parametrize("suffix", ["managed", "example/desired"])
def test_managed_model_reads_require_fleet_read(suffix: str) -> None:
    client, transport, minter = rig({})
    result: Final = client.get(f"/api/v1/fleet/models/{suffix}", headers=minter.headers(role=USAGE_VIEWER_ROLE))
    assert result.status_code == 403, result.text
    assert transport.calls == []


@pytest.mark.parametrize("suffix", ["", "/" + "a" * 32 + "/desired"])
def test_managed_key_reads_require_fleet_read(suffix: str) -> None:
    client, transport, minter = rig({})
    result: Final = client.get(f"/api/v1/fleet/keys{suffix}", headers=minter.headers(role=USAGE_VIEWER_ROLE))
    assert result.status_code == 403, result.text
    assert transport.calls == []


def test_managed_team_routes_have_typed_openapi_contracts() -> None:
    client, _, _ = rig({})
    schema: Final = client.get("/api/v1/openapi.json").json()
    adopt: Final = schema["paths"]["/api/v1/fleet/teams/adopt"]["post"]
    put: Final = schema["paths"]["/api/v1/fleet/teams/{fleet_team_id}"]["put"]
    status: Final = schema["paths"]["/api/v1/fleet/teams/{fleet_team_id}/status"]["get"]
    assert adopt["requestBody"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/FleetTeamAdoption"
    }
    assert put["requestBody"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/FleetTeamBudget"
    }
    assert status["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/FleetTeamStatus"
    }


def test_managed_team_writes_require_fleet_scope_and_runtime_storage() -> None:
    client, transport, minter = rig({})
    request: Final = {"team_alias": "finance", "dataplanes": ["eu"]}
    path: Final = "/api/v1/fleet/teams/adopt"
    denied: Final = client.post(path, headers=minter.headers(role="viewer"), json=request)
    unavailable: Final = client.post(path, headers={"Authorization": f"Bearer {MASTER_KEY}"}, json=request)
    assert denied.status_code == 403, denied.text
    assert unavailable.status_code == 503, unavailable.text
    assert transport.calls == []


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("POST", "adopt", {"team_alias": "finance", "dataplanes": ["eu"]}),
        ("PUT", "example", {"max_budget": 10}),
        ("DELETE", "example", None),
        ("POST", "example/release", {"dataplanes": ["eu"]}),
    ],
)
def test_editor_cannot_adopt_or_update_managed_team(method: str, path: str, payload: dict[str, object] | None) -> None:
    client, transport, minter = rig({})
    reply: Final = client.request(
        method, f"/api/v1/fleet/teams/{path}", headers=minter.headers("eu", role=EDITOR_ROLE), json=payload
    )
    assert reply.status_code == 403, reply.text
    assert reply.json()["detail"] == "Missing fleet write scope."
    assert transport.calls == []


def test_managed_team_budget_rejects_json_boolean() -> None:
    client, transport, _ = rig({})
    response: Final = client.put(
        "/api/v1/fleet/teams/example",
        headers={"Authorization": f"Bearer {MASTER_KEY}"},
        json={"max_budget": True},
    )
    assert response.status_code == 422, response.text
    assert transport.calls == []


@pytest.mark.parametrize(
    "params",
    (
        {"api_key": "literal-forbidden-credential"},
        {"aws_secret_access_key": "literal-forbidden-credential"},
        {"extra_headers": {"Authorization": "literal-forbidden-credential"}},
        {"extras": [{"privateKey": "literal-forbidden-credential"}]},
    ),
)
def test_fleet_model_rejects_raw_credentials_without_echoing_them(params: dict[str, object]) -> None:
    client, transport, _ = rig({})
    response: Final = client.put(
        "/api/v1/fleet/models/example",
        headers={"Authorization": f"Bearer {MASTER_KEY}"},
        json={"model_name": "example", "litellm_params": {"model": "openai/example", **params}, "dataplanes": ["eu"]},
    )
    assert response.status_code == 422, response.text
    assert "literal-forbidden-credential" not in response.text
    assert transport.calls == []


def test_fleet_model_allows_credential_references_but_requires_runtime_storage() -> None:
    client, transport, minter = rig({})
    path: Final = "/api/v1/fleet/models/example"
    body: Final = {
        "model_name": "example",
        "litellm_params": {
            "model": "openai/example",
            "api_key": "os.environ/EXAMPLE_API_KEY",
            "litellm_credential_name": "regional-credential",
            "oauth_client_credentials": True,
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
        },
        "dataplanes": ["eu"],
    }
    denied: Final = client.put(path, headers=minter.headers("eu", role=EDITOR_ROLE), json=body)
    unavailable: Final = client.put(path, headers={"Authorization": f"Bearer {MASTER_KEY}"}, json=body)
    assert denied.status_code == 403, denied.text
    assert unavailable.status_code == 503, unavailable.text
    assert transport.calls == []


@pytest.mark.parametrize(
    "payload",
    (
        {"tpm_limit": True},
        {"rpm_limit": -1},
        {"max_budget": "10"},
        {"models": None},
        {"key": "literal-forbidden-credential", "rpm_limit": 2},
        {"token": "literal-forbidden-credential", "rpm_limit": 2},
        {},
    ),
)
def test_fleet_key_update_rejects_invalid_or_unmanaged_fields_without_echoing_them(payload: dict[str, object]) -> None:
    client, transport, _ = rig({})
    result: Final = client.put(
        "/api/v1/fleet/keys/" + "a" * 32,
        headers={"Authorization": f"Bearer {MASTER_KEY}"},
        json={"dataplanes": ["eu"], **payload},
    )
    assert result.status_code == 422, result.text
    assert "literal-forbidden-credential" not in result.text
    assert transport.calls == []


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    (
        ("POST", "/adopt", {"key_alias": "finance", "dataplanes": ["eu"]}),
        ("PUT", "/" + "a" * 32, {"tpm_limit": 0, "models": [], "max_budget": None, "dataplanes": ["eu"]}),
        ("DELETE", "/" + "a" * 32, None),
        ("POST", "/" + "a" * 32 + "/release", None),
    ),
)
def test_fleet_key_writes_require_fleet_write_and_runtime_storage(
    method: str, path: str, payload: dict[str, object] | None
) -> None:
    client, transport, minter = rig({})
    url: Final = f"/api/v1/fleet/keys{path}"
    denied: Final = client.request(method, url, headers=minter.headers(role="viewer"), json=payload)
    unavailable: Final = client.request(method, url, headers={"Authorization": f"Bearer {MASTER_KEY}"}, json=payload)
    assert denied.status_code == 403, denied.text
    assert unavailable.status_code == 503, unavailable.text
    assert unavailable.headers["content-type"] == "application/problem+json"
    assert unavailable.json() == service_unavailable(NOT_CONFIGURED).model_dump(exclude_none=True)
    assert transport.calls == []


def test_fleet_key_put_documents_both_conflict_responses() -> None:
    client, _, _ = rig({})
    schema: Final = client.get("/api/v1/openapi.json").json()
    put: Final = schema["paths"]["/api/v1/fleet/keys/{fleet_key_id}"]["put"]
    conflict: Final = put["responses"]["409"]["content"]["application/json"]["schema"]
    assert {variant["$ref"] for variant in conflict.get("anyOf", [conflict])} == {
        "#/components/schemas/KeyAdoptionProblem",
        "#/components/schemas/ProblemDetail",
    }


@pytest.mark.parametrize("problem_type", [KeyAdoptionProblem, ModelAdoptionProblem])
def test_fleet_adoption_problem_is_frozen(problem_type: type[KeyAdoptionProblem | ModelAdoptionProblem]) -> None:
    problem: Final = problem_type(
        type="about:blank", title="Conflict", status=409, detail="Adoption failed", conflicts=()
    )
    with pytest.raises(ValidationError, match="Instance is frozen"):
        problem.detail = "Replacement"


def _model(name: str, provider: str, model_id: str, upstream: str | None = None) -> dict[str, object]:
    return {
        "model_name": name,
        "litellm_params": {"model": upstream or f"{provider}/{name}", "custom_llm_provider": provider},
        "model_info": {"id": model_id, "mode": "chat", "db_model": True},
    }


async def _exchange(config: OAuthTokenExchangeConfig, subject_token: str) -> str:
    assert config.audience == "dataplane"
    assert subject_token == "idp-token"
    return "dataplane-token"


def test_fleet_models_unions_deployments_and_groups_them_by_public_name() -> None:
    client, _, minter = rig(
        {
            EU_MODELS: [
                response(200, {"data": [_model("gpt-4o", "azure", "m1"), _model("claude", "anthropic", "m2")]})
            ],
            US_MODELS: [response(200, {"data": [_model("gpt-4o", "openai", "m3")]})],
        }
    )
    body: Final = client.get("/api/v1/fleet/models", headers=minter.headers()).json()
    assert [(m["dataplane_id"], m["model_name"], m["provider"], m["model_id"]) for m in body["items"]] == [
        ("eu", "gpt-4o", "azure", "m1"),
        ("eu", "claude", "anthropic", "m2"),
        ("us", "gpt-4o", "openai", "m3"),
    ]
    assert body["groups"] == [
        {"model_name": "claude", "dataplanes": ["eu"]},
        {"model_name": "gpt-4o", "dataplanes": ["eu", "us"]},
    ]
    assert body["partial"] is False


def test_fleet_models_accepts_a_single_deployment_object_from_a_dataplane() -> None:
    client, _, minter = rig(
        {
            EU_MODELS: [response(200, {"data": _model("gpt-4o", "azure", "m1")})],
            US_MODELS: [response(200, {"data": []})],
        }
    )

    body: Final = client.get("/api/v1/fleet/models", headers=minter.headers()).json()

    assert body["partial"] is False
    assert body["unreachable"] == []
    assert body["items"] == [
        {
            "dataplane_id": "eu",
            "model_name": "gpt-4o",
            "litellm_model": "azure/gpt-4o",
            "provider": "azure",
            "model_id": "m1",
            "mode": "chat",
        }
    ]


def test_fleet_models_tolerates_an_unparseable_dataplane_and_reports_it() -> None:
    client, _, minter = rig(
        {
            EU_MODELS: [response(200, {"data": [_model("gpt-4o", "azure", "m1")]})],
            US_MODELS: [response(200, {"data": "x"})],
        }
    )
    body: Final = client.get("/api/v1/fleet/models", headers=minter.headers()).json()
    assert [m["model_id"] for m in body["items"]] == ["m1"] and body["partial"] is True
    assert body["unreachable"][0]["id"] == "us" and "validation error" in body["unreachable"][0]["reason"]


def test_fleet_teams_counts_members_and_keeps_budget_fields() -> None:
    team: Final = {
        "team_id": "t1",
        "team_alias": "ml",
        "organization_id": None,
        "spend": 12.5,
        "max_budget": 100.0,
        "members_with_roles": [{"user_id": "a", "role": "admin"}, {"user_id": "b", "role": "user"}],
        "models": ["gpt-4o"],
        "blocked": False,
        "metadata": {"ignored": True},
    }
    client, _, minter = rig({EU_TEAMS: [response(200, [team])], US_TEAMS: [response(200, [])]})
    body: Final = client.get("/api/v1/fleet/teams", headers=minter.headers()).json()
    assert body["items"] == [
        {
            "dataplane_id": "eu",
            "team_id": "t1",
            "team_alias": "ml",
            "organization_id": None,
            "spend": 12.5,
            "max_budget": 100.0,
            "members": 2,
            "models": ["gpt-4o"],
            "blocked": False,
        }
    ]


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize(
    "identity",
    [
        {"user_id": "alice"},
        {"user_info": {"user_id": "alice"}},
        {"user_id": "", "user_info": {"user_id": "alice"}},
        {"user_id": "alice", "user_info": {"user_id": "other"}},
    ],
)
def test_fleet_teams_falls_back_to_the_callers_own_teams_when_the_dataplane_refuses_to_list_all(
    identity: dict[str, object], status: int
) -> None:
    own: Final = {"team_id": "t-own", "members_with_roles": [{"user_id": "alice"}]}
    client, transport, minter = rig(
        {
            EU_TEAMS: [
                response(status, {"detail": {"error": "Only admin users can query all teams"}}),
                response(200, [own]),
            ],
            EU_USER_INFO: [response(200, identity)],
            US_TEAMS: [response(200, [])],
        }
    )
    body: Final = client.get("/api/v1/fleet/teams", headers=minter.headers()).json()
    assert [(t["dataplane_id"], t["team_id"], t["members"]) for t in body["items"]] == [("eu", "t-own", 1)]
    assert body["partial"] is False
    eu_calls: Final = [(url, params) for url, params, _ in transport.calls if url in {EU_TEAMS, EU_USER_INFO}]
    assert eu_calls == [
        (EU_TEAMS, None),
        (EU_USER_INFO, None),
        (EU_TEAMS, (("user_id", "alice"),)),
    ]


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize(
    "identity",
    [{}, {"user_id": ""}, {"user_id": "", "user_info": {"user_id": ""}}, {"user_info": {"user_id": ""}}],
)
def test_fleet_teams_keeps_the_refusal_when_user_info_has_no_resolvable_identity(
    identity: dict[str, object], status: int
) -> None:
    client, transport, minter = rig(
        {EU_TEAMS: [response(status)], EU_USER_INFO: [response(200, identity)], US_TEAMS: [response(200, [])]}
    )

    body: Final = client.get("/api/v1/fleet/teams", headers=minter.headers()).json()

    assert body["items"] == []
    assert body["partial"] is True
    assert [entry["id"] for entry in body["unreachable"]] == ["eu"]
    assert [(url, params) for url, params, _ in transport.calls if url in {EU_TEAMS, EU_USER_INFO}] == [
        (EU_TEAMS, None),
        (EU_USER_INFO, None),
    ]


def test_fleet_teams_treats_a_user_info_not_found_as_an_empty_reached_dataplane() -> None:
    client, _, minter = rig(
        {
            EU_TEAMS: [response(403)],
            EU_USER_INFO: [response(404)],
            US_TEAMS: [response(200, [])],
        }
    )

    body: Final = client.get("/api/v1/fleet/teams", headers=minter.headers()).json()

    assert body["items"] == []
    assert body["partial"] is False
    assert body["unreachable"] == []


@pytest.mark.asyncio
async def test_fleet_teams_uses_dataplane_identity_for_oidc_exchange_callers() -> None:
    team: Final = {"team_id": "t-own", "members_with_roles": [{"user_id": "dataplane-user"}]}
    routes: Final = {
        EU_TEAMS: iter(
            [
                response(401, {"detail": {"error": "Only admin users can query all teams"}}),
                response(200, [team]),
            ]
        ),
        EU_USER_INFO: iter([response(200, {"user_id": "dataplane-user"})]),
    }
    transport: Final = RoutedTransport(routes)
    client: Final = DataplaneClient(transport=transport, timeout_seconds=1, retry=RetryPolicy(attempts=1))
    credential: Final = OidcTokenExchange(
        OAuthTokenExchangeConfig(
            token_endpoint="https://identity.test/token",
            client_id="control-plane",
            client_secret="secret",
            profile="rfc8693",
            audience="dataplane",
            scope=None,
        ),
        _exchange,
    )
    dataplane: Final = Dataplane(
        id="eu",
        name="EU",
        url="https://eu.test",
        credential=credential,
        credential_kinds=("oidc_exchange",),
    )
    principal: Final = build_principal(
        default_policy(),
        "idp-subject",
        "idp@example.com",
        frozenset({VIEWER_ROLE}),
        None,
        frozenset({"eu"}),
        "oidc",
    )
    caller: Final = Caller(principal=principal, bearer="idp-token")

    teams: Final = await fetch_teams(client, dataplane, caller)

    assert isinstance(teams, tuple)
    assert tuple(team.team_id for team in teams) == ("t-own",)
    assert [(url, params) for url, params, _ in transport.calls] == [
        (EU_TEAMS, None),
        (EU_USER_INFO, None),
        (EU_TEAMS, (("user_id", "dataplane-user"),)),
    ]
    assert all(
        headers is not None and headers["Authorization"] == "Bearer dataplane-token"
        for _, _, headers in transport.calls
    )


def test_fleet_routes_need_fleet_read_and_503_when_nobody_answers() -> None:
    client, _, minter = rig({EU_TEAMS: [httpx.ConnectError("down")] * 3, US_TEAMS: [response(502, "bad")] * 3})
    denied: Final = client.get("/api/v1/fleet/teams", headers=minter.headers(role=USAGE_VIEWER_ROLE))
    assert denied.status_code == 403 and "fleet:read" in denied.json()["detail"]
    assert client.get("/api/v1/fleet/teams", headers=minter.headers()).status_code == 503


def test_a_team_with_null_spend_lists_as_zero_instead_of_failing_the_fleet() -> None:
    fresh: Final = {"team_id": "new", "spend": None}
    client, _, minter = rig({EU_TEAMS: [response(200, [fresh])], US_TEAMS: [response(200, [])]})
    reply: Final = client.get("/api/v1/fleet/teams", headers=minter.headers())
    assert reply.status_code == 200, reply.text
    body: Final = reply.json()
    assert [(item["team_id"], item["spend"]) for item in body["items"]] == [("new", 0.0)]
    assert body["partial"] is False
