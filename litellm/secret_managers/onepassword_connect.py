"""Reads secrets from 1Password through a 1Password Connect server."""

from collections.abc import Callable, Generator, Mapping
from typing import Final, TypeAlias, TypeVar
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, TypeAdapter

from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client, get_httpx_client
from litellm.types.llms.custom_http import httpxSpecialProvider

_TIMEOUT_SECONDS: Final = 10.0


class _Vault(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str


class _Item(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    title: str


class _Field(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str = ""
    value: str | None = Field(default=None, repr=False)


class _FullItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    fields: tuple[_Field, ...] = ()


_VAULTS: Final = TypeAdapter(tuple[_Vault, ...])
_ITEMS: Final = TypeAdapter(tuple[_Item, ...])
_FULL_ITEM: Final = TypeAdapter(_FullItem)
_SECRET: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)

NamedT = TypeVar("NamedT")


_Ask: TypeAlias = tuple[str, Mapping[str, str]]


def _find(name: str) -> Generator[_Ask, bytes, str | None]:
    """The questions that lead to the field ``name`` points at, written ``vault/item/field``. ``None`` when there
    isn't exactly one."""
    parts: Final = name.split("/")
    if len(parts) != 3 or '"' in name:
        return None
    vault_name, item_name, field_name = parts
    vaults: Final = _VAULTS.validate_json((yield "/v1/vaults", {"filter": f'name eq "{vault_name}"'}))
    vault: Final = _only(tuple(vault for vault in vaults if vault.name == vault_name))
    if vault is None:
        return None
    items_path: Final = f"/v1/vaults/{vault.id}/items"
    items: Final = _ITEMS.validate_json((yield items_path, {"filter": f'title eq "{item_name}"'}))
    item: Final = _only(tuple(item for item in items if item.title == item_name))
    if item is None:
        return None
    full: Final = _FULL_ITEM.validate_json((yield f"{items_path}/{item.id}", {}))
    found: Final = _only(tuple(field for field in full.fields if field.label == field_name))
    return found.value if found is not None else None


def _async_client() -> httpx.AsyncClient:
    return get_async_httpx_client(httpxSpecialProvider.SecretManager).client


def _sync_client() -> httpx.Client:
    return get_httpx_client().client


class OnePasswordConnect(CustomSecretManager):
    """Read only. Reading raises when 1Password can't be asked, so a caller can tell an outage from a missing secret."""

    def __init__(
        self,
        url: str,
        token: str,
        async_client: Callable[[], httpx.AsyncClient] = _async_client,
        sync_client: Callable[[], httpx.Client] = _sync_client,
    ) -> None:
        super().__init__(secret_manager_name="onepassword_connect")
        parts: Final = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("OP_CONNECT_HOST has to be the http or https address of the 1Password Connect server")
        if any((parts.username, parts.password, parts.query, parts.fragment)):
            raise ValueError("OP_CONNECT_HOST can't carry a login, a query, or a fragment")
        if not token:
            raise ValueError("OP_CONNECT_TOKEN has to be an access token of the 1Password Connect server")
        self._url: Final = url.rstrip("/")
        self._token: Final = SecretStr(token)
        self._async_client: Final = async_client
        self._sync_client: Final = sync_client

    @classmethod
    def from_environ(cls, environ: Mapping[str, str]) -> "OnePasswordConnect":
        return cls(environ.get("OP_CONNECT_HOST", ""), environ.get("OP_CONNECT_TOKEN", ""))

    async def async_read_secret(
        self,
        secret_name: str,
        optional_params: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> str | None:
        questions: Final = _find(secret_name)
        client: Final = self._async_client()
        try:
            ask = next(questions)  # rebind-ok: each question depends on the answer before it
            while True:
                ask = questions.send(
                    _body(await client.send(self._request(client, ask, timeout), follow_redirects=False))
                )
        except StopIteration as found:
            return _SECRET.validate_python(found.value)

    def sync_read_secret(
        self,
        secret_name: str,
        optional_params: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> str | None:
        questions: Final = _find(secret_name)
        client: Final = self._sync_client()
        try:
            ask = next(questions)  # rebind-ok: each question depends on the answer before it
            while True:
                ask = questions.send(_body(client.send(self._request(client, ask, timeout), follow_redirects=False)))
        except StopIteration as found:
            return _SECRET.validate_python(found.value)

    def _request(
        self, client: httpx.AsyncClient | httpx.Client, ask: _Ask, timeout: float | httpx.Timeout | None
    ) -> httpx.Request:
        path, query = ask
        return client.build_request(
            "GET",
            f"{self._url}{path}",
            params=query,
            headers={"Authorization": f"Bearer {self._token.get_secret_value()}"},
            timeout=timeout or _TIMEOUT_SECONDS,
        )


def _body(answer: httpx.Response) -> bytes:
    if answer.status_code != 200:
        raise ConnectionError(f"1Password Connect answered {answer.status_code}")
    return answer.content


def _only(found: tuple[NamedT, ...]) -> NamedT | None:
    """1Password allows two things with one name, and neither can be told to be the one an admin meant."""
    return found[0] if len(found) == 1 else None
