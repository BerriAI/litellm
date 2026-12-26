"""A service reads its keys from the secret manager it names, under that manager's own prefixes, and from no other."""

import asyncio
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.proxy import proxy_server
from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.services.configured import configured_services, load_configured_services, named_managers
from litellm.proxy.services.keys import SharedKeys
from litellm.proxy.services.sources import KeySource, parse_named_managers
from litellm.types.proxy.services import ServiceDefinition
from litellm.types.secret_managers.main import KeyManagementSystem

TOKEN: Final = "-".join(("connect", "token", "9f"))
OPS: Final = {
    "name": "ops-1password",
    "key_management_system": "onepassword_connect",
    "environment": {"OP_CONNECT_HOST": "http://connect:8080", "OP_CONNECT_TOKEN": TOKEN},
    "prefixes": ["ops/"],
}
CUSTOM_MANAGER: Final = """
from litellm.integrations.custom_secret_manager import CustomSecretManager


class Manager(CustomSecretManager):
    async def async_read_secret(self, secret_name, optional_params=None, timeout=None):
        return "custom-" + secret_name

    def sync_read_secret(self, secret_name, optional_params=None, timeout=None):
        return "custom-" + secret_name
"""


def vault(name: str, **environment: str) -> dict[str, object]:
    return {
        "name": name,
        "key_management_system": "hashicorp_vault",
        "environment": environment,
        "prefixes": ["agents/"],
    }


def service(source: str, ref: str = "ops/datadog/api") -> dict[str, object]:
    auth: Final = [{"in": "header", "name": "DD-API-KEY", "ref": ref}]
    return {"name": "datadog", "url": "https://api.example.com", "source": source, "auth": auth}


@pytest.fixture(autouse=True)
def nothing_configured_afterwards() -> Iterator[None]:
    yield
    load_configured_services(None)


class Managers:
    """Two managers that hold different keys under one name."""

    def __init__(self) -> None:
        self.down: set[str] = set()
        self.now = 0.0
        self.keys: Final = SharedKeys(
            {name: KeySource(self._reader(name), ("ops/",)) for name in ("default", "ops-1password")}.get,
            lambda: self.now,
        )

    def _reader(self, name: str):
        async def read(ref: str) -> str | None:
            if name in self.down:
                raise ConnectionError(name)
            return f"{name}-key"

        return read

    async def sent(self, source: str, ref: str = "ops/datadog/api") -> str:
        placed: Final = await self.keys.place(ServiceDefinition.model_validate(service(source, ref)))
        return placed.code if isinstance(placed, SessionRefusal) else dict(placed.headers)[b"DD-API-KEY"].decode()


async def test_the_same_name_in_two_managers_is_two_keys() -> None:
    managers: Final = Managers()
    for _ in range(2):
        assert await managers.sent("default") == "default-key"
        assert await managers.sent("ops-1password") == "ops-1password-key"


async def test_when_one_manager_is_down_the_other_one_is_never_asked_instead() -> None:
    managers: Final = Managers()
    await managers.sent("default")
    managers.down.add("ops-1password")
    assert await managers.sent("ops-1password") == "credential_unavailable"
    assert await managers.sent("default") == "default-key"


async def test_a_manager_that_is_not_set_up_or_a_ref_outside_its_prefixes_gives_no_key() -> None:
    managers: Final = Managers()
    assert await managers.sent("gone") == "credential_unavailable"
    assert await managers.sent("ops-1password", "private/datadog/api") == "credential_unavailable"


def test_a_config_file_gives_its_services_the_managers_it_names() -> None:
    load_configured_services([service("ops-1password")], [OPS])
    assert configured_services()["datadog"].definition.source == "ops-1password"
    assert named_managers()["ops-1password"].allows("ops/datadog/api")
    assert not named_managers()["ops-1password"].allows("private/datadog/api")


def test_a_config_service_that_names_an_unknown_manager_stops_the_proxy() -> None:
    with pytest.raises(ValueError, match="other-1password"):
        load_configured_services([service("other-1password")], [OPS])


@pytest.mark.parametrize(
    "change",
    [
        {"name": "default"},
        {"name": "user"},
        {"environment": {"OP_CONNECT_HOST": "http://connect:8080", "OP_CONNECT_TOKEN": None}},
        {"environment": {"OP_CONNECT_HOST": "http://connect:8080", "OP_CONNECT_TOKEN": ""}},
        {"environment": {"OP_CONNECT_HOST": "connect:8080", "OP_CONNECT_TOKEN": TOKEN}},
        {"environment": {"OP_CONNECT_HOST": "http://connect:8080?x=1", "OP_CONNECT_TOKEN": TOKEN}},
        {"environment": {"OP_CONNECT_HOST": "http://connect:8080", "OP_CONNECT_TOKN": TOKEN}},
        {"environment": {"OP_CONNECT_TOKEN": TOKEN}},
        {"prefixes": []},
        {"prefixes": [""]},
        {"key_management_system": "something_else"},
        {"key_management_system": "local"},
        {"key_management_settings": {"primary_secret_nam": "x"}},
        {"token": TOKEN},
        {"environment": TOKEN},
    ],
    ids=str,
)
def test_a_mistake_in_a_manager_stops_the_proxy_without_showing_the_token(change: Mapping[str, object]) -> None:
    with pytest.raises(ValueError, match=r"secret_managers|validation error") as failure:
        parse_named_managers([{**OPS, **change}])
    assert TOKEN not in str(failure.value)


def test_two_managers_can_not_share_a_name() -> None:
    with pytest.raises(ValueError, match="same name"):
        parse_named_managers([OPS, OPS])


@pytest.fixture
def the_proxys_own_manager(monkeypatch: pytest.MonkeyPatch) -> object:
    own: Final = object()
    monkeypatch.setattr(litellm, "secret_manager_client", own)
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.AWS_SECRET_MANAGER)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    return own


async def test_two_vaults_each_use_their_own_address_and_token(
    the_proxys_own_manager: object, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HCP_VAULT_TOKEN", "the-proxys-own")
    for name in ("one", "two"):
        respx_mock.get(f"http://{name}:8200/v1/secret/data/agents/stripe", headers={"X-Vault-Token": name}).respond(
            json={"data": {"data": {"key": f"from-{name}"}}}
        )
    managers: Final = parse_named_managers(
        [vault(name, HCP_VAULT_ADDR=f"http://{name}:8200", HCP_VAULT_TOKEN=name) for name in ("one", "two")]
    )
    assert [await managers[name].read("agents/stripe") for name in ("one", "two")] == ["from-one", "from-two"]
    assert litellm.secret_manager_client is the_proxys_own_manager
    assert litellm._key_management_system is KeyManagementSystem.AWS_SECRET_MANAGER


def test_a_manager_with_its_own_environment_never_gets_the_login_of_the_proxys_own_manager(
    the_proxys_own_manager: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HCP_VAULT_TOKEN", "the-proxys-own")
    with pytest.raises(ValueError, match="team-vault"):
        parse_named_managers([vault("team-vault", HCP_VAULT_ADDR="http://team:8200")])


async def test_a_manager_without_an_environment_uses_the_one_of_the_process(
    the_proxys_own_manager: object, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HCP_VAULT_ADDR", "http://process:8200")
    monkeypatch.setenv("HCP_VAULT_TOKEN", "of-the-process")
    respx_mock.get(
        "http://process:8200/v1/secret/data/agents/stripe", headers={"X-Vault-Token": "of-the-process"}
    ).respond(json={"data": {"data": {"key": "found"}}})
    assert await parse_named_managers([vault("v")])["v"].read("agents/stripe") == "found"


async def test_a_key_that_changed_in_vault_is_seen_by_the_next_read(
    the_proxys_own_manager: object, respx_mock: respx.MockRouter
) -> None:
    primary: Final = {"key_management_settings": {"primary_secret_name": "agents/all"}}
    answers: Final = [
        httpx.Response(200, json={"data": {"data": {"agents/stripe": value}}}) for value in ("first", "second")
    ]
    respx_mock.get("http://one:8200/v1/secret/data/agents/all").mock(side_effect=answers)
    read: Final = parse_named_managers(
        [{**vault("one", HCP_VAULT_ADDR="http://one:8200", HCP_VAULT_TOKEN="t"), **primary}]
    )["one"].read
    assert [await read("agents/stripe"), await read("agents/stripe")] == ["first", "second"]


async def test_a_vault_that_hangs_does_not_hold_up_another_one(
    the_proxys_own_manager: object, respx_mock: respx.MockRouter
) -> None:
    released: Final = threading.Event()

    def hang(_: httpx.Request) -> httpx.Response:
        released.wait(5)
        return httpx.Response(500)

    respx_mock.get("http://hangs:8200/v1/secret/data/agents/stripe").mock(side_effect=hang)
    respx_mock.get("http://works:8200/v1/secret/data/agents/stripe").respond(json={"data": {"data": {"key": "found"}}})
    managers: Final = parse_named_managers(
        [vault(name, HCP_VAULT_ADDR=f"http://{name}:8200", HCP_VAULT_TOKEN="t") for name in ("hangs", "works")]
    )
    hanging: Final = asyncio.create_task(managers["hangs"].read("agents/stripe"))
    try:
        await asyncio.sleep(0.05)
        assert await asyncio.wait_for(managers["works"].read("agents/stripe"), 2) == "found"
    finally:
        released.set()
        with pytest.raises(ValueError, match="No secret found"):
            await hanging


async def test_a_custom_manager_is_loaded_from_beside_the_config_file(
    the_proxys_own_manager: object, tmp_path: Path
) -> None:
    (tmp_path / "team_manager.py").write_text(CUSTOM_MANAGER)
    custom: Final = {
        "name": "team",
        "key_management_system": "custom",
        "key_management_settings": {"custom_secret_manager": "team_manager.Manager"},
        "prefixes": ["agents/"],
    }
    managers: Final = parse_named_managers([custom], str(tmp_path / "config.yaml"))
    assert await managers["team"].read("agents/stripe") == "custom-agents/stripe"
    assert litellm.secret_manager_client is the_proxys_own_manager


BUILT_WITH: Final[Mapping[str, Mapping[str, object]]] = {
    "aws_secret_manager": {"key_management_settings": {"aws_region_name": "eu-west-1"}},
    "aws_kms": {"environment": {"AWS_REGION_NAME": "eu-west-1"}},
    "azure_key_vault": {"environment": {"AZURE_KEY_VAULT_URI": "https://team.vault.azure.net"}},
    "google_secret_manager": {"environment": {"GOOGLE_SECRET_MANAGER_PROJECT_ID": "team"}},
    "google_kms": {"key_management_settings": {"google_kms_resource_name": "projects/team"}},
    "hashicorp_vault": {"environment": {"HCP_VAULT_ADDR": "http://team:8200", "HCP_VAULT_TOKEN": "t"}},
    "cyberark": {"environment": {"CYBERARK_API_BASE": "http://team:8080", "CYBERARK_API_KEY": "k"}},
    "onepassword_connect": {"environment": OPS["environment"]},
}
SDKS: Final = {"azure_key_vault": "azure.keyvault.secrets", "google_kms": "google.cloud.kms_v1", "aws_kms": "boto3"}


@pytest.mark.parametrize(
    "system", [system.value for system in KeyManagementSystem if system.value not in ("local", "custom")]
)
def test_every_kind_of_manager_can_have_a_name_and_leaves_the_proxys_own_in_place(
    system: str, the_proxys_own_manager: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    if system in SDKS:
        pytest.importorskip(SDKS[system])
    if system == "google_kms":
        monkeypatch.setattr("google.cloud.kms_v1.KeyManagementServiceClient", lambda: object())
    entry: Final = {"name": "team", "key_management_system": system, "prefixes": ["agents/"], **BUILT_WITH[system]}
    assert parse_named_managers([entry]).keys() == {"team"}
    assert litellm.secret_manager_client is the_proxys_own_manager
    assert litellm._key_management_system is KeyManagementSystem.AWS_SECRET_MANAGER
