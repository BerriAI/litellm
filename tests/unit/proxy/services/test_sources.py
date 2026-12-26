"""A service reads its keys from the secret manager it names, under that manager's own prefixes, and from no other."""

from collections.abc import Iterator, Mapping
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.services.configured import configured_services, load_configured_services, named_managers
from litellm.proxy.services.keys import SharedKeys
from litellm.proxy.services.sources import KeySource, parse_named_managers
from litellm.types.proxy.services import ServiceDefinition

TOKEN: Final = "-".join(("connect", "token", "9f"))
OPS: Final = {
    "name": "ops-1password",
    "type": "onepassword_connect",
    "url": "http://connect:8080",
    "token": TOKEN,
    "prefixes": ["ops/"],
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
        {"token": None},
        {"token": ""},
        {"prefixes": []},
        {"prefixes": [""]},
        {"prefixes": ["ops"]},
        {"prefixes": ["/"]},
        {"url": "connect:8080"},
        {"url": "http://connect:8080?x=1"},
        {"type": "something_else"},
        {"tokn": "x"},
    ],
    ids=str,
)
def test_a_mistake_in_a_manager_stops_the_proxy_without_showing_the_token(change: Mapping[str, object]) -> None:
    with pytest.raises(ValidationError) as failure:
        parse_named_managers([{**OPS, **change}])
    assert TOKEN not in str(failure.value)


def test_two_managers_can_not_share_a_name() -> None:
    with pytest.raises(ValueError, match="same name"):
        parse_named_managers([OPS, OPS])
