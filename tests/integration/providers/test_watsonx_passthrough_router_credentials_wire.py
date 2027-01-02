import json
import time
import uuid
from pathlib import Path
from typing import Final

import httpx
import jwt
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Gateway, JsonValue, object_value, string_value
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server

_DEPLOYMENT_KEY: Final = "synthetic-watsonx-deployment-key"
_IAM_TOKEN: Final = "synthetic-watsonx-iam-token"
_WATSONX_ENV: Final = (
    "WATSONX_API_KEY",
    "WATSONX_APIKEY",
    "WX_API_KEY",
    "WATSONX_API_BASE",
    "WATSONX_URL",
    "WX_URL",
    "WML_URL",
    "WATSONX_TOKEN",
    "WATSONX_ZENAPIKEY",
)


def _config(directory: Path, api_base: str) -> Path:
    stock: Final = object_value(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final[dict[str, JsonValue]] = {
        **stock,
        "model_list": [
            {
                "model_name": "granite",
                "litellm_params": {
                    "model": "watsonx/ibm/granite-3-8b-instruct",
                    "api_key": _DEPLOYMENT_KEY,
                    "api_base": api_base,
                    "project_id": "synthetic-project",
                    "use_in_pass_through": True,
                },
            }
        ],
    }
    path: Final = directory / "watsonx-passthrough.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_watsonx_passthrough_uses_the_flagged_deployment_key_and_base(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = "watsonx-" + uuid.uuid4().hex

    def respond(request: Request) -> Reply:
        if request.method == "POST" and request.target == "/identity/token":
            assert f"apikey={_DEPLOYMENT_KEY}".encode() in request.body, request.body
            return Reply(body=json.dumps({"access_token": _IAM_TOKEN, "expires_in": 3600}).encode())
        if request.method == "POST" and request.target.startswith("/ml/v1/text/generation?"):
            assert request.headers["authorization"] == f"Bearer {_IAM_TOKEN}", request.headers
            assert marker.encode() in request.body, request.body[:400]
            return Reply(
                body=json.dumps(
                    {"model_id": "ibm/granite-3-8b-instruct", "results": [{"generated_text": marker}]}
                ).encode()
            )
        return Reply(status=404)

    with wire_server(respond) as wire:
        with owned_proxy(
            gateway,
            tmp_path,
            {"WATSONX_IAM_URL": f"{wire.url}/identity/token"},
            config=_config(tmp_path, wire.url),
            remove_environment=_WATSONX_ENV,
        ) as candidate:
            response: Final = candidate.request(
                "POST",
                "/watsonx/ml/v1/text/generation",
                {"model_id": "ibm/granite-3-8b-instruct", "input": marker, "project_id": "synthetic-project"},
            )
            assert response.status_code == 200, response.text
            assert response.json()["results"][0]["generated_text"] == marker
        forwarded: Final = tuple((request.method, request.target.split("?")[0]) for request in wire.drain())
        assert forwarded == (("POST", "/identity/token"), ("POST", "/ml/v1/text/generation")), forwarded


def test_watsonx_passthrough_spends_the_proxy_key_only_for_a_virtual_key_granted_the_route(
    gateway: Gateway, tmp_path: Path
) -> None:
    def respond(request: Request) -> Reply:
        if request.method == "POST" and request.target == "/identity/token":
            return Reply(body=json.dumps({"access_token": _IAM_TOKEN, "expires_in": 3600}).encode())
        if request.method == "POST" and request.target.startswith("/ml/v1/text/generation?"):
            return Reply(
                body=json.dumps(
                    {"model_id": "ibm/granite-3-8b-instruct", "results": [{"generated_text": "granted"}]}
                ).encode()
            )
        return Reply(status=404)

    body: Final[dict[str, JsonValue]] = {
        "model_id": "ibm/granite-3-8b-instruct",
        "input": "route grant",
        "project_id": "synthetic-project",
    }
    with wire_server(respond) as wire:
        with owned_proxy(
            gateway,
            tmp_path,
            {"WATSONX_IAM_URL": f"{wire.url}/identity/token"},
            config=_config(tmp_path, wire.url),
            remove_environment=_WATSONX_ENV,
        ) as candidate:
            with candidate.scenario() as scenario:
                ungranted: Final = candidate.request("POST", "/watsonx/ml/v1/text/generation", body, key=scenario.key())
                assert ungranted.status_code == 403, ungranted.text
                assert "allowed_passthrough_routes" in ungranted.text, ungranted.text
                assert wire.drain() == (), "an ungranted key reached the upstream with the proxy's watsonx key"

                granted: Final = candidate.request(
                    "POST",
                    "/watsonx/ml/v1/text/generation",
                    body,
                    key=scenario.key(allowed_passthrough_routes=["/watsonx"]),
                )
                assert granted.status_code == 200, granted.text
        forwarded: Final = tuple((request.method, request.target.split("?")[0]) for request in wire.drain())
        assert forwarded == (("POST", "/identity/token"), ("POST", "/ml/v1/text/generation")), forwarded


def _two_project_config(directory: Path, wire_url: str) -> Path:
    stock: Final = object_value(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final[dict[str, JsonValue]] = {
        **stock,
        "model_list": [
            {
                "model_name": f"wx-{project}",
                "litellm_params": {
                    "model": "watsonx/ibm/granite-4-h-small",
                    "api_key": f"synthetic-key-{project}",
                    "api_base": f"{wire_url}/{project}",
                    "project_id": project,
                    "use_in_pass_through": True,
                },
            }
            for project in ("project-a", "project-b")
        ],
    }
    path: Final = directory / "watsonx-two-projects.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_watsonx_passthrough_sends_project_b_with_its_own_key_and_checks_the_keys_models(
    gateway: Gateway, tmp_path: Path
) -> None:
    def respond(request: Request) -> Reply:
        if request.method == "POST" and request.target == "/identity/token":
            project: Final = "project-b" if b"apikey=synthetic-key-project-b" in request.body else "project-a"
            return Reply(body=json.dumps({"access_token": f"token-{project}", "expires_in": 3600}).encode())
        if request.method == "POST" and request.target.startswith("/project-b/ml/v1/text/generation?"):
            assert request.headers["authorization"] == "Bearer token-project-b", request.headers
            return Reply(
                body=json.dumps({"model_id": "ibm/granite-4-h-small", "results": [{"generated_text": "b"}]}).encode()
            )
        return Reply(status=404)

    body: Final[dict[str, JsonValue]] = {
        "model_id": "ibm/granite-4-h-small",
        "input": "which project",
        "project_id": "project-b",
    }
    with wire_server(respond) as wire:
        with owned_proxy(
            gateway,
            tmp_path,
            {"WATSONX_IAM_URL": f"{wire.url}/identity/token"},
            config=_two_project_config(tmp_path, wire.url),
            remove_environment=_WATSONX_ENV,
        ) as candidate:
            with candidate.scenario() as scenario:
                refused: Final = candidate.request(
                    "POST",
                    "/watsonx/ml/v1/text/generation",
                    body,
                    key=scenario.key(models=["something-else"], allowed_passthrough_routes=["/watsonx"]),
                )
                assert refused.status_code == 403, refused.text
                assert refused.json()["error"]["type"] == "key_model_access_denied", refused.text
                assert wire.drain() == (), "a key without the deployment's model reached the upstream"

                wrapped_in_query: Final = candidate.request(
                    "POST",
                    "/watsonx/ml/v1/text/generation",
                    body,
                    key=scenario.key(models=["something-else"], allowed_passthrough_routes=["/watsonx"]),
                    params={"query_params": "1"},
                )
                assert wrapped_in_query.status_code == 400, wrapped_in_query.text
                assert wire.drain() == (), "a query string wrapper skipped the key's model check"

                wrapped: Final = candidate.request(
                    "POST",
                    "/watsonx/ml/v1/text/generation",
                    {**body, "custom_body": {**body, "model_id": "meta-llama/llama-3-3-70b-instruct"}},
                    key=scenario.key(models=["wx-project-b"], allowed_passthrough_routes=["/watsonx"]),
                )
                assert wrapped.status_code == 400, wrapped.text
                assert wire.drain() == (), "a custom_body naming another model reached the upstream"

                served: Final = candidate.request(
                    "POST",
                    "/watsonx/ml/v1/text/generation",
                    body,
                    key=scenario.key(models=["wx-project-b"], allowed_passthrough_routes=["/watsonx"]),
                )
                assert served.status_code == 200, served.text
                assert served.json()["results"][0]["generated_text"] == "b"
        forwarded: Final = tuple(wire.drain())
        assert tuple((request.method, request.target.split("?")[0]) for request in forwarded) == (
            ("POST", "/identity/token"),
            ("POST", "/project-b/ml/v1/text/generation"),
        ), forwarded
        assert b"apikey=synthetic-key-project-b" in forwarded[0].body, forwarded[0].body


def _env_only_config(directory: Path) -> Path:
    stock: Final = object_value(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    path: Final = directory / "watsonx-env-only.yaml"
    path.write_text(yaml.safe_dump({**stock, "model_list": []}))
    return path


def test_watsonx_passthrough_checks_the_keys_models_against_the_requested_model_in_env_mode(
    gateway: Gateway, tmp_path: Path
) -> None:
    def respond(request: Request) -> Reply:
        if request.method == "POST" and request.target == "/identity/token":
            assert b"apikey=synthetic-env-key" in request.body, request.body
            return Reply(body=json.dumps({"access_token": _IAM_TOKEN, "expires_in": 3600}).encode())
        if request.method == "POST" and request.target.startswith("/ml/v1/text/generation?"):
            assert request.headers["authorization"] == f"Bearer {_IAM_TOKEN}", request.headers
            return Reply(
                body=json.dumps({"model_id": "ibm/granite-4-h-small", "results": [{"generated_text": "env"}]}).encode()
            )
        return Reply(status=404)

    body: Final[dict[str, JsonValue]] = {
        "model_id": "ibm/granite-4-h-small",
        "input": "env mode",
        "project_id": "synthetic-project",
    }
    with wire_server(respond) as wire:
        with owned_proxy(
            gateway,
            tmp_path,
            {
                "WATSONX_IAM_URL": f"{wire.url}/identity/token",
                "WATSONX_API_KEY": "synthetic-env-key",
                "WATSONX_API_BASE": wire.url,
            },
            config=_env_only_config(tmp_path),
            remove_environment=_WATSONX_ENV,
        ) as candidate:
            with candidate.scenario() as scenario:
                refused: Final = candidate.request(
                    "POST",
                    "/watsonx/ml/v1/text/generation",
                    body,
                    key=scenario.key(models=["something-else"], allowed_passthrough_routes=["/watsonx"]),
                )
                assert refused.status_code == 403, refused.text
                assert refused.json()["error"]["type"] == "key_model_access_denied", refused.text
                assert "watsonx/ibm/granite-4-h-small" in refused.json()["error"]["message"], refused.text
                assert wire.drain() == (), "a key without the requested model reached the upstream"

                served: Final = candidate.request(
                    "POST",
                    "/watsonx/ml/v1/text/generation",
                    body,
                    key=scenario.key(allowed_passthrough_routes=["/watsonx"]),
                )
                assert served.status_code == 200, served.text
                assert served.json()["results"][0]["generated_text"] == "env"
        forwarded: Final = tuple((request.method, request.target.split("?")[0]) for request in wire.drain())
        assert forwarded == (("POST", "/identity/token"), ("POST", "/ml/v1/text/generation")), forwarded


def _one_project_two_deployments_config(
    directory: Path, wire_url: str, *, priced: bool = False, jwt_auth: bool = False
) -> Path:
    stock: Final = object_value(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final[dict[str, JsonValue]] = {
        **stock,
        **(
            {
                "general_settings": {
                    **object_value(stock["general_settings"]),
                    "enable_jwt_auth": True,
                    "litellm_jwtauth": {
                        "user_id_jwt_field": "sub",
                        "team_ids_jwt_field": "groups",
                        "enforce_team_based_model_access": True,
                    },
                }
            }
            if jwt_auth
            else {}
        ),
        "model_list": [
            {
                "model_name": f"wx-{name}",
                "litellm_params": {
                    "model": f"watsonx/ibm/{name}-model",
                    "api_key": f"synthetic-key-{name}",
                    "api_base": f"{wire_url}/{name}",
                    "project_id": "shared-project",
                    "use_in_pass_through": True,
                },
                **({"model_info": {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}} if priced else {}),
            }
            for name in ("first", "second")
        ],
    }
    path: Final = directory / "watsonx-one-project-two-deployments.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_watsonx_passthrough_serves_a_model_less_call_with_the_equal_deployment_the_key_is_allowed(
    gateway: Gateway, tmp_path: Path
) -> None:
    def respond(request: Request) -> Reply:
        if request.method == "POST" and request.target == "/identity/token":
            name: Final = "second" if b"apikey=synthetic-key-second" in request.body else "first"
            return Reply(body=json.dumps({"access_token": f"token-{name}", "expires_in": 3600}).encode())
        if request.method == "GET" and request.target.startswith(
            ("/first/ml/v4/deployments?", "/second/ml/v4/deployments?")
        ):
            served_by: Final = request.target.split("/")[1]
            assert request.headers["authorization"] == f"Bearer token-{served_by}", request.headers
            return Reply(body=json.dumps({"resources": [], "served_by": served_by}).encode())
        return Reply(status=404)

    params: Final = {"project_id": "shared-project"}
    with wire_server(respond) as wire:
        with owned_proxy(
            gateway,
            tmp_path,
            {"WATSONX_IAM_URL": f"{wire.url}/identity/token"},
            config=_one_project_two_deployments_config(tmp_path, wire.url),
            remove_environment=_WATSONX_ENV,
        ) as candidate:
            with candidate.scenario() as scenario:
                refused: Final = candidate.request(
                    "GET",
                    "/watsonx/ml/v4/deployments",
                    key=scenario.key(models=["something-else"], allowed_passthrough_routes=["/watsonx"]),
                    params=params,
                )
                assert refused.status_code == 403, refused.text
                assert refused.json()["error"]["type"] == "key_model_access_denied", refused.text
                assert wire.drain() == (), "a key allowed neither deployment reached the upstream"

                second: Final = candidate.request(
                    "GET",
                    "/watsonx/ml/v4/deployments",
                    key=scenario.key(models=["wx-second"], allowed_passthrough_routes=["/watsonx"]),
                    params=params,
                )
                assert second.status_code == 200, second.text
                assert second.json()["served_by"] == "second", second.text

                first: Final = candidate.request(
                    "GET",
                    "/watsonx/ml/v4/deployments",
                    key=scenario.key(models=["wx-first", "wx-second"], allowed_passthrough_routes=["/watsonx"]),
                    params=params,
                )
                assert first.status_code == 200, first.text
                assert first.json()["served_by"] == "first", first.text

                team_second: Final = candidate.request(
                    "GET",
                    "/watsonx/ml/v4/deployments",
                    key=scenario.key(
                        team_id=scenario.team(models=["wx-second"]), allowed_passthrough_routes=["/watsonx"]
                    ),
                    params=params,
                )
                assert team_second.status_code == 200, team_second.text
                assert team_second.json()["served_by"] == "second", team_second.text

                _ = wire.drain()
                no_common: Final = candidate.request(
                    "GET",
                    "/watsonx/ml/v4/deployments",
                    key=scenario.key(
                        team_id=scenario.team(models=["wx-first"]),
                        models=["wx-second"],
                        allowed_passthrough_routes=["/watsonx"],
                    ),
                    params=params,
                )
                assert no_common.status_code == 403, no_common.text
                assert wire.drain() == (), "a key and team with no deployment in common reached the upstream"

                group_team: Final = scenario.team(models=["something-else"])
                group: Final = candidate.request(
                    "POST",
                    "/v1/access_group",
                    {
                        "access_group_name": f"integration-{uuid.uuid4().hex}",
                        "access_model_names": ["wx-second"],
                        "assigned_team_ids": [group_team],
                    },
                )
                assert group.status_code == 201, group.text
                scenario.cleanups.callback(
                    candidate.request, "DELETE", f"/v1/access_group/{string_value(group.json()['access_group_id'])}"
                )
                team_group_second: Final = candidate.request(
                    "GET",
                    "/watsonx/ml/v4/deployments",
                    key=scenario.key(team_id=group_team, models=["wx-second"], allowed_passthrough_routes=["/watsonx"]),
                    params=params,
                )
                assert team_group_second.status_code == 200, team_group_second.text
                assert team_group_second.json()["served_by"] == "second", team_group_second.text


def test_watsonx_passthrough_checks_the_model_budgets_of_the_deployment_that_serves_a_model_less_call(
    gateway: Gateway, tmp_path: Path
) -> None:
    def respond(request: Request) -> Reply:
        if request.method == "POST" and request.target == "/identity/token":
            name: Final = "second" if b"apikey=synthetic-key-second" in request.body else "first"
            return Reply(body=json.dumps({"access_token": f"token-{name}", "expires_in": 3600}).encode())
        if request.method == "GET" and request.target.startswith(
            ("/first/ml/v4/deployments?", "/second/ml/v4/deployments?")
        ):
            return Reply(body=json.dumps({"resources": [], "served_by": request.target.split("/")[1]}).encode())
        return Reply(status=404)

    params: Final = {"project_id": "shared-project"}
    spent: Final[dict[str, JsonValue]] = {"budget_limit": 0, "time_period": "1d"}
    with wire_server(respond) as wire:
        with owned_proxy(
            gateway,
            tmp_path,
            {"WATSONX_IAM_URL": f"{wire.url}/identity/token"},
            config=_one_project_two_deployments_config(tmp_path, wire.url, priced=True),
            remove_environment=_WATSONX_ENV,
        ) as candidate:
            with candidate.scenario() as scenario:
                other_budget: Final = candidate.request(
                    "GET",
                    "/watsonx/ml/v4/deployments",
                    key=scenario.key(
                        models=["wx-second"],
                        model_max_budget={"wx-first": spent},
                        allowed_passthrough_routes=["/watsonx"],
                    ),
                    params=params,
                )
                assert other_budget.status_code == 200, other_budget.text
                assert other_budget.json()["served_by"] == "second", other_budget.text

                _ = wire.drain()
                key_budget: Final = candidate.request(
                    "GET",
                    "/watsonx/ml/v4/deployments",
                    key=scenario.key(
                        models=["wx-second"],
                        model_max_budget={"wx-second": spent},
                        allowed_passthrough_routes=["/watsonx"],
                    ),
                    params=params,
                )
                assert key_budget.status_code == 422, key_budget.text
                assert key_budget.json()["error"]["type"] == "budget_exceeded", key_budget.text
                assert wire.drain() == (), "a key over its budget for the serving deployment reached the upstream"

                owner: Final = f"integration-{uuid.uuid4().hex}"
                candidate.post("/user/new", {"user_id": owner, "model_max_budget": {"wx-second": spent}})
                scenario.cleanups.callback(scenario.delete_user, owner)
                user_budget: Final = candidate.request(
                    "GET",
                    "/watsonx/ml/v4/deployments",
                    key=scenario.key(models=["wx-second"], user_id=owner, allowed_passthrough_routes=["/watsonx"]),
                    params=params,
                )
                assert user_budget.status_code == 422, user_budget.text
                assert user_budget.json()["error"]["type"] == "budget_exceeded", user_budget.text
                assert wire.drain() == (), "a user over its budget for the serving deployment reached the upstream"


def test_watsonx_passthrough_checks_a_jwt_users_model_budget_on_the_deployment_its_team_is_allowed(
    gateway: Gateway, tmp_path: Path
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))

    def respond(request: Request) -> Reply:
        if request.method == "GET" and request.target == "/jwks":
            return Reply(body=json.dumps({"keys": [{**public_key, "kid": "watsonx-budget-key"}]}).encode())
        if request.method == "POST" and request.target == "/identity/token":
            name: Final = "second" if b"apikey=synthetic-key-second" in request.body else "first"
            return Reply(body=json.dumps({"access_token": f"token-{name}", "expires_in": 3600}).encode())
        if request.method == "GET" and request.target.startswith(
            ("/first/ml/v4/deployments?", "/second/ml/v4/deployments?")
        ):
            return Reply(body=json.dumps({"resources": [], "served_by": request.target.split("/")[1]}).encode())
        return Reply(status=404)

    spent: Final[dict[str, JsonValue]] = {"budget_limit": 0, "time_period": "1d"}
    with wire_server(respond) as wire:
        with owned_proxy(
            gateway,
            tmp_path,
            {"WATSONX_IAM_URL": f"{wire.url}/identity/token", "JWT_PUBLIC_KEY_URL": f"{wire.url}/jwks"},
            config=_one_project_two_deployments_config(tmp_path, wire.url, priced=True, jwt_auth=True),
            remove_environment=_WATSONX_ENV,
        ) as candidate:
            with candidate.scenario() as scenario:

                def list_deployments_as(user_id: str) -> httpx.Response:
                    team_id: Final = scenario.team(
                        models=["wx-second"],
                        allowed_passthrough_routes=["/watsonx"],
                        members_with_roles=[{"role": "user", "user_id": user_id}],
                    )
                    token: Final = jwt.encode(
                        {"sub": user_id, "groups": [team_id], "exp": int(time.time()) + 300},
                        private_key,
                        algorithm="RS256",
                        headers={"kid": "watsonx-budget-key"},
                    )
                    return candidate.request(
                        "GET", "/watsonx/ml/v4/deployments", key=token, params={"project_id": "shared-project"}
                    )

                other_budget: Final = list_deployments_as(scenario.user(model_max_budget={"wx-first": spent}))
                assert other_budget.status_code == 200, other_budget.text
                assert other_budget.json()["served_by"] == "second", other_budget.text

                _ = wire.drain()
                user_budget: Final = list_deployments_as(scenario.user(model_max_budget={"wx-second": spent}))
                assert user_budget.status_code == 422, user_budget.text
                assert user_budget.json()["error"]["type"] == "budget_exceeded", user_budget.text
                assert not [seen for seen in wire.drain() if "/ml/v4/deployments" in seen.target], (
                    "a JWT user over its budget for the serving deployment reached the upstream"
                )
