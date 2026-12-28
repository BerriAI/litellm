from collections.abc import Mapping
from typing import Final

import httpx
import pytest

import litellm
from litellm.proxy.proxy_server import ProxyConfig
from litellm.secret_managers.main import get_secret_str
from litellm.secret_managers.onepassword_connect import OnePasswordConnect
from litellm.types.secret_managers.main import KeyManagementSystem

TOKEN: Final = "-".join(("connect", "token", "9f"))


class Connect:
    """A 1Password Connect server that answers like the real one, filters included."""

    def __init__(self) -> None:
        self.vaults: list[Mapping[str, str]] = [{"id": "v1", "name": "ops"}, {"id": "v2", "name": "private"}]
        self.items: list[Mapping[str, str]] = [{"id": "i1", "title": "datadog"}, {"id": "i2", "title": "stripe"}]
        self.fields: list[Mapping[str, str]] = [{"id": "f1", "label": "api", "value": "first"}, {"id": "f2"}]
        self.answer: httpx.Response | None = None
        self.asked: list[httpx.Request] = []
        transport: Final = httpx.MockTransport(self._handle)
        self.http: Final = httpx.AsyncClient(transport=transport, follow_redirects=True)
        self.sync_http: Final = httpx.Client(transport=transport, follow_redirects=True)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request)
        if self.answer is not None:
            return self.answer
        if request.headers["authorization"] != f"Bearer {TOKEN}":
            return httpx.Response(401)
        wanted: Final = request.url.params.get("filter", "").partition(" eq ")[2].strip('"')
        match request.url.path:
            case "/base/v1/vaults":
                return httpx.Response(200, json=[vault for vault in self.vaults if vault["name"] == wanted])
            case "/base/v1/vaults/v1/items":
                return httpx.Response(200, json=[item for item in self.items if item["title"] == wanted])
            case "/base/v1/vaults/v1/items/i1":
                return httpx.Response(200, json={"id": "i1", "title": "datadog", "fields": self.fields})
            case _:
                return httpx.Response(200, json=[])

    def manager(self, token: str = TOKEN) -> OnePasswordConnect:
        return OnePasswordConnect("http://connect:8080/base/", token, lambda: self.http, lambda: self.sync_http)

    async def read(self, name: str, token: str = TOKEN) -> str | None:
        return await self.manager(token).async_read_secret(name)


async def test_a_field_is_read_by_vault_item_and_label() -> None:
    connect: Final = Connect()
    assert await connect.read("ops/datadog/api") == "first"
    connect.fields = [{"id": "f1", "label": "api", "value": "second"}]
    assert await connect.read("ops/datadog/api") == "second"


@pytest.mark.parametrize(
    "name", ["other/datadog/api", "ops/other/api", "ops/datadog/other", "ops/datadog", "ops/datadog/api/x", 'a"/b/c']
)
async def test_a_secret_that_is_not_there_is_none(name: str) -> None:
    assert await Connect().read(name) is None


@pytest.mark.parametrize("kind", ["vaults", "items", "fields"])
async def test_two_with_the_same_name_are_never_guessed_between(kind: str) -> None:
    connect: Final = Connect()
    setattr(connect, kind, [*getattr(connect, kind), {**getattr(connect, kind)[0], "id": "copy"}])
    assert await connect.read("ops/datadog/api") is None


@pytest.mark.parametrize("answer", [httpx.Response(500), httpx.Response(403), httpx.Response(200, text="<html>")])
async def test_a_failing_server_raises_instead_of_saying_the_secret_is_gone(answer: httpx.Response) -> None:
    connect: Final = Connect()
    connect.answer = answer
    with pytest.raises((ConnectionError, ValueError)) as failure:
        await connect.read("ops/datadog/api")
    assert TOKEN not in str(failure.value)


async def test_the_token_never_follows_a_redirect() -> None:
    connect: Final = Connect()
    connect.answer = httpx.Response(302, headers={"location": "http://elsewhere/v1/vaults"})
    with pytest.raises(ConnectionError):
        await connect.read("ops/datadog/api")
    assert [request.url.host for request in connect.asked] == ["connect"]


async def test_a_wrong_token_is_an_outage_and_the_token_is_not_shown() -> None:
    connect: Final = Connect()
    with pytest.raises(ConnectionError):
        await connect.read("ops/datadog/api", token="wrong")
    assert TOKEN not in repr(vars(connect.manager()))


async def test_a_config_value_can_come_from_1password_when_it_is_the_proxys_own_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "secret_manager_client", Connect().manager())
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setenv("ONLY_IN_THE_ENVIRONMENT", "from-env")
    assert get_secret_str("os.environ/ops/datadog/api") == "first"
    assert get_secret_str("os.environ/ONLY_IN_THE_ENVIRONMENT") == "from-env"


def test_the_proxy_can_start_with_1password_as_its_own_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "secret_manager_client", None)
    monkeypatch.setattr(litellm, "_key_management_system", None)
    monkeypatch.setenv("OP_CONNECT_HOST", "http://connect:8080")
    monkeypatch.setenv("OP_CONNECT_TOKEN", TOKEN)
    ProxyConfig().initialize_secret_manager("onepassword_connect")
    assert isinstance(litellm.secret_manager_client, OnePasswordConnect)
