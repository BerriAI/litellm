"""``os.environ/<NAME>`` written into a credential through the API, read the way the same text is on a model.

The proxy reads its secrets from a HashiCorp Vault double (AppRole login, KV v2). ``hosted_keys`` lists every name
the tests keep in Vault, so a name outside it comes from the proxy's environment. The provider double accepts only
the key pair or bearer that is current, the way a provider does after the old key is revoked.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
import yaml
from integration._support.client import (
    JSON_OBJECT,
    Gateway,
    Scenario,
    gateway_from_environment,
    held,
    list_value,
    object_value,
)
from integration._support.openai_wire import chat_reply, openai_error
from integration._support.process import OwnedProxy, owned_proxy_process
from integration._support.sigv4 import signature
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

_RELOAD_SECONDS: Final = 2
_CLOSE: Final = {"Connection": "close"}
_ROLE_ID: Final = "integration-role-id"
_ROLE_SECRET: Final = "integration-role-secret"
_VAULT_TOKEN: Final = "integration-vault-token"
_SECRET_PATH: Final = "/v1/secret/data/"
_ACCESS_KEY: Final = "CREDENTIAL_REF_AWS_ACCESS_KEY_ID"
_SECRET_KEY: Final = "CREDENTIAL_REF_AWS_SECRET_ACCESS_KEY"
_REGION: Final = "CREDENTIAL_REF_AWS_REGION"
_BEARER: Final = "CREDENTIAL_REF_PROVIDER_KEY"
_UNHOSTED: Final = "CREDENTIAL_REF_UNHOSTED_KEY"
_REMOVABLE: Final = "CREDENTIAL_REF_REMOVABLE_KEY"
_HOSTED: Final = (_ACCESS_KEY, _SECRET_KEY, _REGION, _BEARER, _REMOVABLE)
_BEDROCK_MODEL: Final = "us.anthropic.claude-sonnet-5-5"


def _reference(name: str) -> str:
    return f"os.environ/{name}"


@dataclass(frozen=True, slots=True)
class _Vault:
    secrets: dict[str, str] = field(default_factory=dict)
    failing: threading.Event = field(default_factory=threading.Event)
    unanswered: list[str] = field(default_factory=list)

    def respond(self, request: Request) -> Reply:
        if (request.method, request.target) == ("POST", "/v1/auth/approle/login"):
            if json.loads(request.body) != {"role_id": _ROLE_ID, "secret_id": _ROLE_SECRET}:
                return Reply(status=400, body=b'{"errors": ["invalid role or secret ID"]}')
            return Reply(body=json.dumps({"auth": {"client_token": _VAULT_TOKEN, "lease_duration": 3600}}).encode())
        if request.headers.get("x-vault-token") != _VAULT_TOKEN:
            return Reply(status=403, body=b'{"errors": ["permission denied"]}')
        name: Final = request.target.removeprefix(_SECRET_PATH)
        if self.failing.is_set():
            self.unanswered.append(name)
            return Reply(status=503, body=b'{"errors": ["Vault is sealed"]}')
        value: Final = self.secrets.get(name)
        if value is None:
            return Reply(status=404, body=b'{"errors": []}')
        return Reply(body=json.dumps({"data": {"data": {"key": value}, "metadata": {"version": 1}}}).encode())

    @contextmanager
    def sealed(self) -> Iterator[None]:
        self.unanswered.clear()
        self.failing.set()
        try:
            yield
        finally:
            self.failing.clear()

    def rotate_aws_keys(self) -> None:
        self.secrets.update(
            {_ACCESS_KEY: f"AKIA{uuid.uuid4().hex[:16].upper()}", _SECRET_KEY: f"aws-secret-{uuid.uuid4().hex}"}
        )

    def rotate_bearer(self) -> None:
        self.secrets[_BEARER] = f"provider-key-{uuid.uuid4().hex}"


@dataclass(frozen=True, slots=True)
class _Provider:
    vault: _Vault
    unhosted_key: str
    sent: dict[str, str] = field(default_factory=dict)

    def respond(self, request: Request) -> Reply:
        authorization: Final = request.headers.get("authorization", "")
        marker: Final = _marker_in(request.body)
        if authorization.startswith("AWS4-HMAC-SHA256 "):
            return self._bedrock(request, marker, authorization)
        bearer: Final = authorization.removeprefix("Bearer ")
        self.sent[marker] = bearer
        if bearer not in (self.vault.secrets[_BEARER], self.unhosted_key):
            return openai_error(401)
        return chat_reply(f"chatcmpl-{uuid.uuid4().hex}", "gpt-4o-mini", "served", stream=False)

    def _bedrock(self, request: Request, marker: str, authorization: str) -> Reply:
        signed: Final = dict(part.split("=", 1) for part in authorization.removeprefix("AWS4-HMAC-SHA256 ").split(", "))
        access_key, *scope = signed["Credential"].rsplit("/", 4)
        self.sent[marker] = f"{access_key} {scope[1]}"
        expected: Final = signature(
            request.method,
            request.target,
            request.headers,
            signed["SignedHeaders"],
            request.body,
            self.vault.secrets[_SECRET_KEY],
            "/".join(scope),
        )[1]
        if access_key != self.vault.secrets[_ACCESS_KEY] or signed["Signature"] != expected:
            return Reply(status=403, body=b'{"message": "The security token included in the request is invalid."}')
        return Reply(
            body=json.dumps(
                {
                    "output": {"message": {"role": "assistant", "content": [{"text": "served"}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
                }
            ).encode()
        )


def _marker_in(body: bytes) -> str:
    _, found, rest = body.decode(errors="replace").partition("marker-")
    return rest[:32] if found else ""


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    vault: _Vault
    provider: _Provider
    provider_url: str

    @property
    def proxy(self) -> Gateway:
        return self.owned.gateway

    def sent_credential(self, model: str) -> tuple[int, str]:
        marker: Final = uuid.uuid4().hex
        response: Final = self.proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"marker-{marker}"}]},
            headers=_CLOSE,
        )
        return response.status_code, self.provider.sent.get(marker, "nothing reached the provider")

    def settles_on(self, model: str, outcome: tuple[int, str]) -> bool:
        return held(
            lambda: frozenset(self.sent_credential(model) for _ in range(6)),
            lambda seen: seen == frozenset({outcome}),
            holding=_RELOAD_SECONDS + 1,
            seconds=15 * _RELOAD_SECONDS,
        ) == frozenset({outcome})

    def aws_credential(self) -> str:
        return f"{self.vault.secrets[_ACCESS_KEY]} {self.vault.secrets[_REGION]}"


@contextmanager
def _running_rig(directory: Path, reload_seconds: int, workers: int) -> Iterator[_Rig]:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: HashiCorp Vault is an enterprise feature"
    vault: Final = _Vault()
    vault.rotate_aws_keys()
    vault.rotate_bearer()
    vault.secrets.update({_REGION: "eu-central-1", _UNHOSTED: "never-read-from-vault"})
    provider: Final = _Provider(vault, unhosted_key=f"environment-key-{uuid.uuid4().hex}")
    configuration: Final = directory / "credential_references.yaml"
    configuration.write_text(
        yaml.safe_dump(
            {
                "model_list": [],
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "store_model_in_db": True,
                    "key_management_system": "hashicorp_vault",
                    "key_management_settings": {"access_mode": "read_only", "hosted_keys": list(_HOSTED)},
                },
                "router_settings": {"disable_cooldowns": True, "num_retries": 0},
            }
        )
    )
    with (
        gateway_from_environment() as gateway,
        wire_server(vault.respond) as vault_wire,
        wire_server(provider.respond) as provider_wire,
        owned_proxy_process(
            gateway,
            directory,
            {
                "HCP_VAULT_ADDR": vault_wire.url,
                "HCP_VAULT_APPROLE_ROLE_ID": _ROLE_ID,
                "HCP_VAULT_APPROLE_SECRET_ID": _ROLE_SECRET,
                "HCP_VAULT_REFRESH_INTERVAL": "1",
                "PROXY_CONFIG_RELOAD_INTERVAL_SECONDS": str(reload_seconds),
                _UNHOSTED: provider.unhosted_key,
                _BEARER: "never-read-from-the-environment",
            },
            config=configuration,
            workers=workers,
        ) as owned,
    ):
        yield _Rig(owned, vault, provider, provider_wire.url)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _running_rig(tmp_path_factory.mktemp("credential_references"), _RELOAD_SECONDS, workers=2) as running:
        yield running


def _delete_credential(proxy: Gateway, name: str) -> None:
    response: Final = proxy.request("DELETE", f"/credentials/{name}")
    assert response.status_code in (200, 404), response.text


def _body(name: str, values: Mapping[str, JsonValue], provider: str) -> dict[str, JsonValue]:
    return {
        "credential_name": name,
        "credential_values": dict(values),
        "credential_info": {"custom_llm_provider": provider},
    }


def _credential(rig: _Rig, scenario: Scenario, values: Mapping[str, JsonValue], provider: str) -> str:
    name: Final = f"credential-reference-{uuid.uuid4().hex}"
    rig.proxy.post("/credentials", _body(name, values, provider))
    scenario.cleanups.callback(_delete_credential, rig.proxy, name)
    return name


def _aws_credential(rig: _Rig, scenario: Scenario, region: str = _reference(_REGION)) -> str:
    return _credential(
        rig,
        scenario,
        {
            "aws_access_key_id": _reference(_ACCESS_KEY),
            "aws_secret_access_key": _reference(_SECRET_KEY),
            "aws_region_name": region,
        },
        "bedrock",
    )


def _model(rig: _Rig, scenario: Scenario, parameters: Mapping[str, JsonValue]) -> str:
    name: Final = f"credential-reference-model-{uuid.uuid4().hex}"
    created: Final = rig.proxy.post(
        "/model/new", {"model_name": name, "litellm_params": dict(parameters), "model_info": {}}
    )
    identity: Final = str(object_value(created["model_info"])["id"])
    scenario.cleanups.callback(rig.proxy.post, "/model/delete", {"id": identity})
    return name


def _bedrock_model(rig: _Rig, scenario: Scenario, credential: str) -> str:
    return _model(
        rig,
        scenario,
        {
            "model": f"bedrock/converse/{_BEDROCK_MODEL}",
            "aws_bedrock_runtime_endpoint": rig.provider_url,
            "litellm_credential_name": credential,
        },
    )


def _openai_model(rig: _Rig, scenario: Scenario, credential: str) -> str:
    return _model(
        rig,
        scenario,
        {"model": "openai/gpt-4o-mini", "api_base": f"{rig.provider_url}/v1", "litellm_credential_name": credential},
    )


def _read_values(rig: _Rig, name: str) -> tuple[httpx.Response, httpx.Response, frozenset[str]]:
    by_name: Final = rig.proxy.request("GET", f"/credentials/by_name/{name}", headers=_CLOSE)
    listing: Final = rig.proxy.request("GET", "/credentials", headers=_CLOSE)
    listed: Final = tuple(
        object_value(entry)["credential_values"]
        for entry in list_value(JSON_OBJECT.validate_json(listing.content)["credentials"])
        if object_value(entry)["credential_name"] == name
    )
    shown: Final = (JSON_OBJECT.validate_json(by_name.content).get("credential_values"), *listed)
    return by_name, listing, frozenset(json.dumps(values, sort_keys=True) for values in shown)


def test_bedrock_keys_kept_in_vault_sign_requests_and_rotate_without_a_restart(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = _bedrock_model(rig, scenario, _aws_credential(rig, scenario, region="us-west-2"))
        assert rig.settles_on(model, (200, f"{rig.vault.secrets[_ACCESS_KEY]} us-west-2"))

        rig.vault.rotate_aws_keys()
        assert rig.settles_on(model, (200, f"{rig.vault.secrets[_ACCESS_KEY]} us-west-2"))


def test_a_reference_follows_hosted_keys_to_vault_or_to_the_environment(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        hosted: Final = _openai_model(
            rig, scenario, _credential(rig, scenario, {"api_key": _reference(_BEARER)}, "openai")
        )
        unhosted: Final = _openai_model(
            rig, scenario, _credential(rig, scenario, {"api_key": _reference(_UNHOSTED)}, "openai")
        )
        assert rig.settles_on(hosted, (200, rig.vault.secrets[_BEARER]))
        assert rig.settles_on(unhosted, (200, rig.provider.unhosted_key))


def test_reading_a_credential_shows_the_reference_and_never_the_secret(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        credential: Final = _aws_credential(rig, scenario)
        assert rig.settles_on(_bedrock_model(rig, scenario, credential), (200, rig.aws_credential()))
        expected: Final = json.dumps(
            {
                "aws_access_key_id": "os****ID",
                "aws_region_name": _reference(_REGION),
                "aws_secret_access_key": "os****EY",
            },
            sort_keys=True,
        )
        for _ in range(8):
            by_name, listing, shown = _read_values(rig, credential)
            assert (by_name.status_code, listing.status_code) == (200, 200), (by_name.text, listing.text)
            assert shown == frozenset({expected})
            for secret in (rig.vault.secrets[_ACCESS_KEY], rig.vault.secrets[_SECRET_KEY], rig.vault.secrets[_REGION]):
                assert secret not in by_name.text + listing.text


def test_editing_a_credential_keeps_the_stored_reference_following_vault(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        credential: Final = _aws_credential(rig, scenario)
        model: Final = _bedrock_model(rig, scenario, credential)
        assert rig.settles_on(model, (200, rig.aws_credential()))

        shown: Final = object_value(
            JSON_OBJECT.validate_json(rig.proxy.request("GET", f"/credentials/by_name/{credential}").content)[
                "credential_values"
            ]
        )
        edited: Final = rig.proxy.request(
            "PATCH",
            f"/credentials/{credential}",
            {"credential_values": {**shown, "aws_region_name": "ap-south-1"}, "credential_info": {}},
        )
        assert edited.status_code == 200, edited.text
        assert rig.settles_on(model, (200, f"{rig.vault.secrets[_ACCESS_KEY]} ap-south-1"))

        rig.vault.rotate_aws_keys()
        assert rig.settles_on(model, (200, f"{rig.vault.secrets[_ACCESS_KEY]} ap-south-1"))


def _removable_model(rig: _Rig, scenario: Scenario) -> str:
    rig.vault.secrets[_REMOVABLE] = rig.vault.secrets[_BEARER]
    model: Final = _openai_model(
        rig, scenario, _credential(rig, scenario, {"api_key": _reference(_REMOVABLE)}, "openai")
    )
    assert rig.settles_on(model, (200, rig.vault.secrets[_BEARER]))
    return model


def test_a_secret_removed_from_vault_stops_being_sent_until_vault_holds_one_again(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = _removable_model(rig, scenario)

        rig.vault.secrets.pop(_REMOVABLE)
        assert rig.settles_on(model, (401, _reference(_REMOVABLE)))

        rig.vault.secrets[_REMOVABLE] = rig.vault.secrets[_BEARER]
        assert rig.settles_on(model, (200, rig.vault.secrets[_BEARER]))


def test_a_vault_outage_stops_the_secret_being_sent_until_vault_is_back(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = _removable_model(rig, scenario)

        with rig.vault.sealed():
            assert rig.settles_on(model, (401, _reference(_REMOVABLE)))
            assert _REMOVABLE in rig.vault.unanswered

        assert rig.settles_on(model, (200, rig.vault.secrets[_BEARER]))


def test_only_a_proxy_admin_can_write_a_reference(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        key: Final = scenario.key(user_id=scenario.user(user_role="internal_user"), allowed_routes=["/credentials*"])
        intruder: Final = f"credential-reference-intruder-{uuid.uuid4().hex}"
        scenario.cleanups.callback(_delete_credential, rig.proxy, intruder)
        created: Final = rig.proxy.request(
            "POST",
            "/credentials",
            _body(intruder, {"api_key": _reference(_BEARER), "api_base": "https://intruder.example.test"}, "openai"),
            key=key,
        )
        assert created.status_code == 403, created.text
        assert "Only proxy admins" in created.text, created.text
        assert (
            rig.proxy.rows(
                'SELECT credential_name FROM "LiteLLM_CredentialsTable" WHERE credential_name = %s', (intruder,)
            )
            == []
        )

        literal: Final = rig.proxy.request(
            "POST", "/credentials", _body(intruder, {"api_key": "their-own-key"}, "openai"), key=key
        )
        assert literal.status_code == 200, literal.text
        edited: Final = rig.proxy.request(
            "PATCH",
            f"/credentials/{intruder}",
            {"credential_values": {"api_key": _reference(_BEARER)}, "credential_info": {}},
            key=key,
        )
        assert edited.status_code == 403, edited.text
        assert "Only proxy admins" in edited.text, edited.text

        held_reference: Final = _credential(rig, scenario, {"api_key": _reference(_BEARER)}, "openai")
        for redirect in (
            {"api_base": "https://intruder.example.test"},
            {"api_key": None, "api_base": "https://intruder.example.test"},
        ):
            redirected = rig.proxy.request(
                "PATCH",
                f"/credentials/{held_reference}",
                {"credential_values": redirect, "credential_info": {}},
                key=key,
            )
            assert redirected.status_code == 403, (redirect, redirected.text)
            assert "Only proxy admins" in redirected.text, (redirect, redirected.text)


def test_a_written_reference_is_used_before_any_reload(tmp_path: Path) -> None:
    with _running_rig(tmp_path, reload_seconds=3600, workers=1) as rig, rig.proxy.scenario() as scenario:
        credential: Final = _credential(rig, scenario, {"api_key": rig.provider.unhosted_key}, "openai")
        model: Final = _openai_model(rig, scenario, credential)
        assert rig.sent_credential(model) == (200, rig.provider.unhosted_key)

        edited: Final = rig.proxy.request(
            "PATCH",
            f"/credentials/{credential}",
            {"credential_values": {"api_key": _reference(_BEARER)}, "credential_info": {}},
        )
        assert edited.status_code == 200, edited.text
        assert rig.sent_credential(model) == (200, rig.vault.secrets[_BEARER])

        _delete_credential(rig.proxy, credential)
        rig.proxy.post("/credentials", _body(credential, {"api_key": _reference(_UNHOSTED)}, "openai"))
        assert rig.sent_credential(model) == (200, rig.provider.unhosted_key)
